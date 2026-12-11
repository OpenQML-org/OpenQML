"""Cross-framework pulse-level lowering, noise-aware mapping, and OpenPulse QASM3 export."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation
from ..sim.dense import statevector

_UNSUPPORTED_PULSE_OPS = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | {
        "if_else",
        "classical_set",
        "index_error",
    }
)

NativeBasis = Literal["ibm_ecr", "cz_native"]
EnvelopeKind = Literal["GaussianDRAG", "Square", "CosineTapered", "FrameChange", "Acquire"]

_SUPPORTED_BASES = frozenset({"ibm_ecr", "cz_native"})
_SUPPORTED_ENVELOPES = frozenset(
    {"GaussianDRAG", "Square", "CosineTapered", "FrameChange", "Acquire"}
)


def _validate_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a real number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"{name} must be finite and > 0; got {fval}.")
    return fval


def _validate_error_rate(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a real number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval < 1.0):
        raise ValidationError(f"{name} must be finite and in [0, 1); got {fval}.")
    return fval


def _normalize_per_qubit_float(
    value: float | Sequence[float] | Mapping[int, float],
    num_qubits: int,
    name: str,
    *,
    is_error: bool = False,
) -> dict[int, float]:
    validator = _validate_error_rate if is_error else _validate_positive_float
    if isinstance(value, Mapping):
        out: dict[int, float] = {}
        for k, v in value.items():
            q = _validate_int(k, f"{name} qubit key", minimum=0)
            if q >= num_qubits:
                raise ValidationError(f"{name} qubit key {q} out of range [0, {num_qubits}).")
            out[q] = validator(v, f"{name}[{q}]")
        if len(out) != num_qubits:
            missing = [q for q in range(num_qubits) if q not in out]
            raise ValidationError(f"{name} mapping missing qubits {missing}.")
        return out
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != num_qubits:
            raise ValidationError(
                f"{name} sequence length {len(value)} != num_qubits ({num_qubits})."
            )
        return {q: validator(value[q], f"{name}[{q}]") for q in range(num_qubits)}
    scalar = validator(value, name)
    return {q: scalar for q in range(num_qubits)}


@dataclass(frozen=True)
class HardwareTopology:
    "Physical qubit coupling graph, gate durations, error rates, and T1/T2 coherence parameters."

    num_qubits: int
    coupling_edges: tuple[tuple[int, int], ...]
    single_qubit_duration_ns: float = 35.0
    two_qubit_duration_ns: float = 300.0
    single_qubit_errors: float | Sequence[float] | Mapping[int, float] = 1e-3
    two_qubit_errors: float | Mapping[tuple[int, int], float] = 1e-2
    t1_ns: float | Sequence[float] | Mapping[int, float] = 100_000.0
    t2_ns: float | Sequence[float] | Mapping[int, float] = 80_000.0
    name: str = "custom"

    def __post_init__(self) -> None:
        n = _validate_int(self.num_qubits, "num_qubits", minimum=1)
        object.__setattr__(self, "num_qubits", n)

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("name must be a non-empty string.")

        s_dur = _validate_positive_float(self.single_qubit_duration_ns, "single_qubit_duration_ns")
        t_dur = _validate_positive_float(self.two_qubit_duration_ns, "two_qubit_duration_ns")
        object.__setattr__(self, "single_qubit_duration_ns", s_dur)
        object.__setattr__(self, "two_qubit_duration_ns", t_dur)

        if isinstance(self.coupling_edges, (str, bytes, Mapping)):
            raise ValidationError("coupling_edges must be a sequence of (u, v) pairs.")
        try:
            raw_edges = list(self.coupling_edges)
        except TypeError as exc:
            raise ValidationError("coupling_edges must be an iterable of (u, v) pairs.") from exc

        canonical_edges: list[tuple[int, int]] = []
        seen_edges: set[tuple[int, int]] = set()
        for edge in raw_edges:
            if not isinstance(edge, Sequence) or isinstance(edge, (str, bytes)) or len(edge) != 2:
                raise ValidationError(f"Each coupling edge must be a 2-tuple (u, v); got {edge!r}.")
            u = _validate_int(edge[0], "edge[0]", minimum=0)
            v = _validate_int(edge[1], "edge[1]", minimum=0)
            if u >= n or v >= n:
                raise ValidationError(f"Coupling edge ({u}, {v}) out of range [0, {n}).")
            if u == v:
                raise ValidationError(f"Self-loop coupling edge ({u}, {v}) is not allowed.")
            pair = (min(u, v), max(u, v))
            if pair not in seen_edges:
                seen_edges.add(pair)
                canonical_edges.append(pair)
        object.__setattr__(self, "coupling_edges", tuple(canonical_edges))

        sq_err = _normalize_per_qubit_float(
            self.single_qubit_errors, n, "single_qubit_errors", is_error=True
        )
        object.__setattr__(self, "single_qubit_errors", sq_err)

        if isinstance(self.two_qubit_errors, Mapping):
            tq_err: dict[tuple[int, int], float] = {}
            for edge_key, val in self.two_qubit_errors.items():
                if not isinstance(edge_key, Sequence) or len(edge_key) != 2:
                    raise ValidationError(f"two_qubit_errors key must be (u, v); got {edge_key!r}.")
                u = _validate_int(edge_key[0], "two_qubit_errors key[0]", minimum=0)
                v = _validate_int(edge_key[1], "two_qubit_errors key[1]", minimum=0)
                pair = (min(u, v), max(u, v))
                if pair not in seen_edges:
                    raise ValidationError(f"two_qubit_errors key {pair} is not in coupling_edges.")
                tq_err[pair] = _validate_error_rate(val, f"two_qubit_errors[{pair}]")
            for pair in canonical_edges:
                tq_err.setdefault(pair, 1e-2)
            object.__setattr__(self, "two_qubit_errors", tq_err)
        else:
            scalar_2q = _validate_error_rate(self.two_qubit_errors, "two_qubit_errors")
            object.__setattr__(
                self, "two_qubit_errors", {pair: scalar_2q for pair in canonical_edges}
            )

        t1_map = _normalize_per_qubit_float(self.t1_ns, n, "t1_ns", is_error=False)
        t2_map = _normalize_per_qubit_float(self.t2_ns, n, "t2_ns", is_error=False)
        for q in range(n):
            if t2_map[q] > 2.0 * t1_map[q] + 1e-9:
                raise ValidationError(
                    f"Qubit {q} violates physical coherence bound T2 <= 2*T1: "
                    f"T2={t2_map[q]} ns > 2*T1={2.0 * t1_map[q]} ns."
                )
        object.__setattr__(self, "t1_ns", t1_map)
        object.__setattr__(self, "t2_ns", t2_map)

    @classmethod
    def linear(
        cls,
        n: int,
        *,
        single_qubit_duration_ns: float = 35.0,
        two_qubit_duration_ns: float = 300.0,
        single_qubit_errors: float | Sequence[float] | Mapping[int, float] = 1e-3,
        two_qubit_errors: float | Mapping[tuple[int, int], float] = 1e-2,
        t1_ns: float | Sequence[float] | Mapping[int, float] = 100_000.0,
        t2_ns: float | Sequence[float] | Mapping[int, float] = 80_000.0,
    ) -> HardwareTopology:
        num = _validate_int(n, "n", minimum=1)
        edges = tuple((i, i + 1) for i in range(num - 1))
        return cls(
            num_qubits=num,
            coupling_edges=edges,
            single_qubit_duration_ns=single_qubit_duration_ns,
            two_qubit_duration_ns=two_qubit_duration_ns,
            single_qubit_errors=single_qubit_errors,
            two_qubit_errors=two_qubit_errors,
            t1_ns=t1_ns,
            t2_ns=t2_ns,
            name=f"linear_{num}",
        )

    @classmethod
    def ring(
        cls,
        n: int,
        *,
        single_qubit_duration_ns: float = 35.0,
        two_qubit_duration_ns: float = 300.0,
        single_qubit_errors: float | Sequence[float] | Mapping[int, float] = 1e-3,
        two_qubit_errors: float | Mapping[tuple[int, int], float] = 1e-2,
        t1_ns: float | Sequence[float] | Mapping[int, float] = 100_000.0,
        t2_ns: float | Sequence[float] | Mapping[int, float] = 80_000.0,
    ) -> HardwareTopology:
        num = _validate_int(n, "n", minimum=2)
        edges = [(i, i + 1) for i in range(num - 1)]
        if num >= 3:
            edges.append((num - 1, 0))
        return cls(
            num_qubits=num,
            coupling_edges=tuple(edges),
            single_qubit_duration_ns=single_qubit_duration_ns,
            two_qubit_duration_ns=two_qubit_duration_ns,
            single_qubit_errors=single_qubit_errors,
            two_qubit_errors=two_qubit_errors,
            t1_ns=t1_ns,
            t2_ns=t2_ns,
            name=f"ring_{num}",
        )

    @classmethod
    def grid(
        cls,
        rows: int,
        cols: int,
        *,
        single_qubit_duration_ns: float = 35.0,
        two_qubit_duration_ns: float = 300.0,
        single_qubit_errors: float | Sequence[float] | Mapping[int, float] = 1e-3,
        two_qubit_errors: float | Mapping[tuple[int, int], float] = 1e-2,
        t1_ns: float | Sequence[float] | Mapping[int, float] = 100_000.0,
        t2_ns: float | Sequence[float] | Mapping[int, float] = 80_000.0,
    ) -> HardwareTopology:
        r_cnt = _validate_int(rows, "rows", minimum=1)
        c_cnt = _validate_int(cols, "cols", minimum=1)
        edges: list[tuple[int, int]] = []
        for r in range(r_cnt):
            for c in range(c_cnt):
                u = r * c_cnt + c
                if c + 1 < c_cnt:
                    edges.append((u, u + 1))
                if r + 1 < r_cnt:
                    edges.append((u, u + c_cnt))
        return cls(
            num_qubits=r_cnt * c_cnt,
            coupling_edges=tuple(edges),
            single_qubit_duration_ns=single_qubit_duration_ns,
            two_qubit_duration_ns=two_qubit_duration_ns,
            single_qubit_errors=single_qubit_errors,
            two_qubit_errors=two_qubit_errors,
            t1_ns=t1_ns,
            t2_ns=t2_ns,
            name=f"grid_{r_cnt}x{c_cnt}",
        )

    @classmethod
    def heavy_hex(
        cls,
        n: int,
        *,
        single_qubit_duration_ns: float = 35.0,
        two_qubit_duration_ns: float = 300.0,
        single_qubit_errors: float | Sequence[float] | Mapping[int, float] = 1e-3,
        two_qubit_errors: float | Mapping[tuple[int, int], float] = 1e-2,
        t1_ns: float | Sequence[float] | Mapping[int, float] = 100_000.0,
        t2_ns: float | Sequence[float] | Mapping[int, float] = 80_000.0,
    ) -> HardwareTopology:
        """Build a connected heavy-hex lattice subgraph of n qubits (bipartite, max degree <= 3)."""
        num = _validate_int(n, "n", minimum=1)
        if num == 1:
            edges: tuple[tuple[int, int], ...] = ()
        else:
            # Generate a brickwork hexagonal lattice large enough to hold >= num vertices
            # after edge subdivision (each hex edge gets 1 degree-2 ancilla qubit).
            side = max(3, int(math.ceil(math.sqrt(num))) + 2)
            base_adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for r in range(side):
                for c in range(side):
                    base_adj.setdefault((r, c), [])
            for r in range(side):
                for c in range(side):
                    if c + 1 < side:
                        base_adj[(r, c)].append((r, c + 1))
                        base_adj[(r, c + 1)].append((r, c))
                    if r + 1 < side and ((r + c) % 2 == 0):
                        base_adj[(r, c)].append((r + 1, c))
                        base_adj[(r + 1, c)].append((r, c))

            # Subdivide every base edge with an edge-qubit to form a heavy-hex lattice
            hh_adj: dict[object, list[object]] = {}
            for u, nbrs in base_adj.items():
                hh_adj.setdefault(u, [])
                for v in nbrs:
                    if u < v:
                        mid = ("edge", u, v)
                        hh_adj[mid] = [u, v]
                        hh_adj[u].append(mid)
                        hh_adj.setdefault(v, []).append(mid)

            # BFS from (0, 0) to take a connected induced subgraph of exactly `num` qubits
            ordered: list[object] = []
            visited: set[object] = {(0, 0)}
            queue: deque[object] = deque([(0, 0)])
            while queue and len(ordered) < num:
                curr = queue.popleft()
                ordered.append(curr)
                for nxt in hh_adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

            idx_map = {node: idx for idx, node in enumerate(ordered)}
            edge_list: list[tuple[int, int]] = []
            for node in ordered:
                u = idx_map[node]
                for nxt in hh_adj[node]:
                    if nxt in idx_map:
                        v = idx_map[nxt]
                        if u < v:
                            edge_list.append((u, v))
            edges = tuple(edge_list)

        return cls(
            num_qubits=num,
            coupling_edges=edges,
            single_qubit_duration_ns=single_qubit_duration_ns,
            two_qubit_duration_ns=two_qubit_duration_ns,
            single_qubit_errors=single_qubit_errors,
            two_qubit_errors=two_qubit_errors,
            t1_ns=t1_ns,
            t2_ns=t2_ns,
            name=f"heavy_hex_{num}",
        )

    def adjacency(self) -> dict[int, set[int]]:
        adj: dict[int, set[int]] = {q: set() for q in range(self.num_qubits)}
        for u, v in self.coupling_edges:
            adj[u].add(v)
            adj[v].add(u)
        return adj

    def has_edge(self, u: int, v: int) -> bool:
        pair = (min(u, v), max(u, v))
        return pair in self.two_qubit_errors

    def get_1q_error(self, q: int) -> float:
        return float(self.single_qubit_errors[q])

    def get_2q_error(self, u: int, v: int) -> float:
        pair = (min(u, v), max(u, v))
        if pair not in self.two_qubit_errors:
            raise ValidationError(f"Edge ({u}, {v}) is not in coupling_edges.")
        return float(self.two_qubit_errors[pair])

    def get_t1(self, q: int) -> float:
        return float(self.t1_ns[q])

    def get_t2(self, q: int) -> float:
        return float(self.t2_ns[q])

    def distance_matrix(self, *, error_weight: float = 0.0) -> np.ndarray:
        """All-pairs shortest-path distances (hop count or noise-weighted)."""
        if isinstance(error_weight, bool) or not isinstance(error_weight, Real):
            raise ValidationError(
                f"error_weight must be a real number in [0, 1]; got {error_weight!r}."
            )
        ew = float(error_weight)
        if not math.isfinite(ew) or not (0.0 <= ew <= 1.0):
            raise ValidationError(f"error_weight must be finite and in [0, 1]; got {ew}.")
        n = self.num_qubits
        dist = np.full((n, n), float("inf"), dtype=np.float64)
        np.fill_diagonal(dist, 0.0)
        for u, v in self.coupling_edges:
            err = self.get_2q_error(u, v)
            infid = -math.log(max(1.0 - err, 1e-12)) if err > 0.0 else 0.0
            w = (1.0 - ew) * 1.0 + ew * (1.0 + 10.0 * infid)
            dist[u, v] = w
            dist[v, u] = w
        for k in range(n):
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        return dist


@dataclass(frozen=True)
class PulseInstruction:
    """A single scheduled physical pulse or virtual phase-frame instruction."""

    channel: str
    start_ns: float
    duration_ns: float
    envelope: EnvelopeKind
    params: dict[str, float] = field(default_factory=dict)
    qubits: tuple[int, ...] = ()
    gate_name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.channel, str) or not self.channel:
            raise ValidationError("PulseInstruction.channel must be a non-empty string.")
        if self.envelope not in _SUPPORTED_ENVELOPES:
            raise ValidationError(
                f"envelope must be one of {sorted(_SUPPORTED_ENVELOPES)}; got {self.envelope!r}."
            )
        if isinstance(self.start_ns, bool) or not isinstance(self.start_ns, Real):
            raise ValidationError(
                f"start_ns must be a finite real number >= 0; got {self.start_ns!r}."
            )
        if isinstance(self.duration_ns, bool) or not isinstance(self.duration_ns, Real):
            raise ValidationError(
                f"duration_ns must be a finite real number >= 0; got {self.duration_ns!r}."
            )
        start = float(self.start_ns)
        dur = float(self.duration_ns)
        if not math.isfinite(start) or start < 0.0:
            raise ValidationError(f"start_ns must be finite and >= 0; got {start}.")
        if not math.isfinite(dur) or dur < 0.0:
            raise ValidationError(f"duration_ns must be finite and >= 0; got {dur}.")
        if self.envelope == "FrameChange" and dur != 0.0:
            raise ValidationError("Virtual Z FrameChange instruction must have duration_ns == 0.0.")
        if not isinstance(self.params, Mapping):
            raise ValidationError("PulseInstruction.params must be a mapping.")
        clean_params: dict[str, float] = {}
        for k, v in self.params.items():
            if isinstance(v, bool) or not isinstance(v, Real):
                raise ValidationError(
                    f"PulseInstruction.params[{k!r}] must be a finite real number; got {v!r}."
                )
            fv = float(v)
            if not math.isfinite(fv):
                raise ValidationError(f"PulseInstruction.params[{k!r}] must be finite; got {fv}.")
            clean_params[str(k)] = fv
        clean_qubits = tuple(
            _validate_int(q, "PulseInstruction.qubits element", minimum=0) for q in self.qubits
        )
        object.__setattr__(self, "start_ns", start)
        object.__setattr__(self, "duration_ns", dur)
        object.__setattr__(self, "params", clean_params)
        object.__setattr__(self, "qubits", clean_qubits)

    @property
    def end_ns(self) -> float:
        return self.start_ns + self.duration_ns


@dataclass(frozen=True)
class PulseSchedule:
    """Complete physical pulse schedule with OpenPulse QASM3 serialization."""

    instructions: tuple[PulseInstruction, ...]
    num_qubits: int
    native_basis: NativeBasis = "ibm_ecr"

    @property
    def total_duration_ns(self) -> float:
        if not self.instructions:
            return 0.0
        return max(inst.end_ns for inst in self.instructions)

    def channels(self) -> tuple[str, ...]:
        seen: list[str] = []
        for inst in self.instructions:
            if inst.channel not in seen:
                seen.append(inst.channel)
        return tuple(seen)

    def channel_instructions(self, channel: str) -> tuple[PulseInstruction, ...]:
        return tuple(inst for inst in self.instructions if inst.channel == channel)

    def to_openpulse_qasm(self) -> str:
        """Export OpenQASM 3.0 + defcalgrammar 'openpulse' calibration & schedule text."""
        lines: list[str] = [
            "OPENQASM 3.0;",
            'defcalgrammar "openpulse";',
            "",
            "cal {",
            "    extern port d_port;",
            "    extern port u_port;",
            "    extern port m_port;",
            (
                "    extern gaussian_drag(complex[float[64]] amp, duration dur, duration "
                "sigma, float[64] beta) -> waveform;"
            ),
            "    extern square(complex[float[64]] amp, duration dur) -> waveform;",
            (
                "    extern cosine_tapered(complex[float[64]] amp, duration dur, duration "
                "risefall) -> waveform;"
            ),
        ]
        for ch in self.channels():
            if ch.startswith("d"):
                lines.append(f"    frame {ch}_frame = newframe(d_port, 5.0e9, 0.0);")
            elif ch.startswith("u"):
                lines.append(f"    frame {ch}_frame = newframe(u_port, 4.9e9, 0.0);")
            elif ch.startswith("m"):
                lines.append(f"    frame {ch}_frame = newframe(m_port, 6.5e9, 0.0);")
            else:
                raise ValidationError(f"Unsupported pulse channel prefix in {ch!r}.")
        lines.append("}")
        lines.append("")

        # Emit unique defcal blocks per (gate_name, qubits, envelope)
        emitted_defcals: set[tuple[str, tuple[int, ...]]] = set()
        for inst in self.instructions:
            key = (inst.gate_name or inst.envelope, inst.qubits)
            if key in emitted_defcals:
                continue
            emitted_defcals.add(key)
            q_str = ", ".join(f"${q}" for q in inst.qubits)
            if inst.envelope == "FrameChange":
                lines.append(f"defcal rz(angle[64] theta) {q_str} {{")
                lines.append(f"    shift_phase({inst.channel}_frame, -theta);")
                lines.append("}")
            elif inst.gate_name in {"rx", "ry"}:
                pi_amp = inst.params.get("pi_amp", 0.5)
                sigma = inst.params.get("sigma_ns", 8.75)
                beta = inst.params.get("beta", 0.5)
                lines.append(f"defcal {inst.gate_name}(angle[64] theta) {q_str} {{")
                if inst.gate_name == "ry":
                    lines.append(f"    shift_phase({inst.channel}_frame, pi / 2);")
                lines.append(
                    f"    play({inst.channel}_frame, "
                    f"gaussian_drag((theta / pi) * {pi_amp:.6f}, {inst.duration_ns:.2f}ns, "
                    f"{sigma:.2f}ns, {beta:.4f}));"
                )
                if inst.gate_name == "ry":
                    lines.append(f"    shift_phase({inst.channel}_frame, -pi / 2);")
                lines.append("}")
            elif inst.envelope == "GaussianDRAG":
                amp = inst.params.get("amp", 0.25)
                sigma = inst.params.get("sigma_ns", 8.75)
                beta = inst.params.get("beta", 0.5)
                gname = inst.gate_name or "x"
                lines.append(f"defcal {gname} {q_str} {{")
                lines.append(
                    f"    play({inst.channel}_frame, "
                    f"gaussian_drag({amp:.6f}, {inst.duration_ns:.2f}ns, "
                    f"{sigma:.2f}ns, {beta:.4f}));"
                )
                lines.append("}")
            elif inst.envelope == "CosineTapered":
                amp = inst.params.get("amp", 0.35)
                rf = inst.params.get("risefall_ns", 30.0)
                gname = inst.gate_name or ("cx" if self.native_basis == "ibm_ecr" else "cz")
                lines.append(f"defcal {gname} {q_str} {{")
                lines.append(
                    f"    play({inst.channel}_frame, "
                    f"cosine_tapered({amp:.6f}, {inst.duration_ns:.2f}ns, "
                    f"{rf:.2f}ns));"
                )
                if gname == "cx":
                    tgt = inst.qubits[1] if len(inst.qubits) > 1 else inst.qubits[0]
                    lines.append(
                        f"    play(d{tgt}_frame, square(0.100000, {inst.duration_ns:.2f}ns));"
                    )
                lines.append("}")
            elif inst.envelope == "Square":
                amp = inst.params.get("amp", 0.2)
                gname = inst.gate_name or "reset"
                lines.append(f"defcal {gname} {q_str} {{")
                lines.append(
                    f"    play({inst.channel}_frame, square({amp:.6f}, {inst.duration_ns:.2f}ns));"
                )
                lines.append("}")
            elif inst.envelope == "Acquire":
                lines.append(f"defcal measure {q_str} -> bit {{")
                lines.append(
                    f"    play({inst.channel}_frame, square(0.250000, {inst.duration_ns:.2f}ns));"
                )
                lines.append(
                    f"    return capture_v0({inst.channel}_frame, {inst.duration_ns:.2f}ns);"
                )
                lines.append("}")
            else:
                raise ValidationError(f"Unsupported pulse envelope {inst.envelope!r}.")
            lines.append("")

        lines.append("// Scheduled physical pulse timeline")
        for inst in self.instructions:
            if inst.envelope == "FrameChange":
                phase = inst.params.get("phase", 0.0)
                lines.append(
                    f"// t=[{inst.start_ns:.2f}ns, {inst.end_ns:.2f}ns] "
                    f"{inst.channel}: FrameChange(phase={phase:.6f})"
                )
            elif inst.envelope == "GaussianDRAG":
                lines.append(
                    f"// t=[{inst.start_ns:.2f}ns, {inst.end_ns:.2f}ns] "
                    f"{inst.channel}: GaussianDRAG(amp={inst.params.get('amp', 0.0):.4f}, "
                    f"sigma={inst.params.get('sigma_ns', 0.0):.2f}ns, "
                    f"beta={inst.params.get('beta', 0.0):.3f})"
                )
            elif inst.envelope == "CosineTapered":
                lines.append(
                    f"// t=[{inst.start_ns:.2f}ns, {inst.end_ns:.2f}ns] "
                    f"{inst.channel}: CosineTapered(amp={inst.params.get('amp', 0.0):.4f}, "
                    f"risefall={inst.params.get('risefall_ns', 0.0):.2f}ns)"
                )
            elif inst.envelope == "Square":
                lines.append(
                    f"// t=[{inst.start_ns:.2f}ns, {inst.end_ns:.2f}ns] "
                    f"{inst.channel}: Square(amp={inst.params.get('amp', 0.0):.4f})"
                )
            elif inst.envelope == "Acquire":
                lines.append(
                    f"// t=[{inst.start_ns:.2f}ns, {inst.end_ns:.2f}ns] "
                    f"{inst.channel}: Acquire(dur={inst.duration_ns:.2f}ns)"
                )
            else:
                raise ValidationError(f"Unsupported pulse envelope {inst.envelope!r}.")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class PulseCompilationReport:
    """Compilation summary including routed circuit, pulse schedule, and fidelity estimate."""

    compiled_circuit: Circuit
    schedule: PulseSchedule
    initial_layout: dict[int, int]
    final_layout: dict[int, int]
    swap_count: int
    native_basis: NativeBasis
    total_duration_ns: float
    gate_fidelity: float
    decoherence_factor: float
    estimated_fidelity: float
    gate_counts: dict[str, int]
    pulse_counts: dict[str, int]

    def to_openpulse_qasm(self) -> str:
        return self.schedule.to_openpulse_qasm()


def _su2_zyz_angles(U: np.ndarray) -> tuple[float, float, float]:
    """Euler ZYZ decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam)."""
    u = np.asarray(U, dtype=np.complex128)
    det = np.linalg.det(u)
    alpha = 0.5 * float(np.angle(det))
    v = u * np.exp(-1.0j * alpha)
    a, b = v[0, 0], v[0, 1]
    theta = 2.0 * float(math.atan2(abs(b), abs(a)))
    if theta < 1e-12:
        return float(math.remainder(2.0 * float(np.angle(v[1, 1])), 2.0 * math.pi)), 0.0, 0.0
    if abs(math.pi - theta) < 1e-12:
        return float(math.remainder(2.0 * float(np.angle(v[1, 0])), 2.0 * math.pi)), math.pi, 0.0
    sum_half = -float(np.angle(v[0, 0]))
    diff_half = float(np.angle(v[1, 0]))
    phi = float(math.remainder(sum_half + diff_half, 2.0 * math.pi))
    lam = float(math.remainder(sum_half - diff_half, 2.0 * math.pi))
    return phi, float(theta), lam


def _op_1q_unitary(op: Operation) -> np.ndarray:
    if op.name == "unitary" and op.matrix is not None:
        return np.asarray(op.matrix, dtype=np.complex128)
    sub = Circuit(1).append(Operation(op.name, (0,), op.params, matrix=op.matrix))
    c0 = np.asarray(statevector(sub), dtype=np.complex128)
    c1 = np.asarray(statevector(Circuit(1).x(0).compose(sub)), dtype=np.complex128)
    return np.column_stack([c0, c1])


def _emit_1q_native(ops: list[Operation], q: int, U: np.ndarray, basis: NativeBasis) -> None:
    phi, theta, lam = _su2_zyz_angles(U)
    if basis == "ibm_ecr":
        if abs(theta) < 1e-12:
            ang = math.remainder(phi + lam, 2.0 * math.pi)
            if abs(ang) > 1e-12:
                ops.append(Operation("rz", (q,), (ang,)))
            return
        if abs(theta - math.pi) < 1e-12:
            if abs(lam) > 1e-12:
                ops.append(Operation("rz", (q,), (lam,)))
            ops.append(Operation("x", (q,)))
            ang_p = math.remainder(phi + math.pi, 2.0 * math.pi)
            if abs(ang_p) > 1e-12:
                ops.append(Operation("rz", (q,), (ang_p,)))
            return
        if abs(lam) > 1e-12:
            ops.append(Operation("rz", (q,), (lam,)))
        ops.append(Operation("sx", (q,)))
        ops.append(Operation("rz", (q,), (math.remainder(theta + math.pi, 2.0 * math.pi),)))
        ops.append(Operation("sx", (q,)))
        ang_f = math.remainder(phi + math.pi, 2.0 * math.pi)
        if abs(ang_f) > 1e-12:
            ops.append(Operation("rz", (q,), (ang_f,)))
        return

    # cz_native: {rz, rx, ry, cz}
    if abs(theta) < 1e-12:
        ang = math.remainder(phi + lam, 2.0 * math.pi)
        if abs(ang) > 1e-12:
            ops.append(Operation("rz", (q,), (ang,)))
        return
    if abs(lam) > 1e-12:
        ops.append(Operation("rz", (q,), (lam,)))
    ops.append(Operation("ry", (q,), (theta,)))
    if abs(phi) > 1e-12:
        ops.append(Operation("rz", (q,), (phi,)))


class PulseLoweringCompiler:
    """Noise-aware hardware mapper, SWAP router, basis lowerer, and pulse scheduler."""

    def __init__(
        self,
        topology: HardwareTopology,
        *,
        native_basis: NativeBasis = "ibm_ecr",
    ) -> None:
        if not isinstance(topology, HardwareTopology):
            raise ValidationError("topology must be a HardwareTopology instance.")
        if native_basis not in _SUPPORTED_BASES:
            raise ValidationError(
                f"native_basis must be one of {sorted(_SUPPORTED_BASES)}; got {native_basis!r}."
            )
        self.topology = topology
        self.native_basis: NativeBasis = native_basis

    def _validate_circuit(self, circuit: Circuit) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if circuit.parameters:
            raise ValidationError(
                f"PulseLoweringCompiler requires bound numeric parameters; "
                f"got unbound parameters {sorted(circuit.parameters)}."
            )
        if circuit.num_qubits > self.topology.num_qubits:
            raise ValidationError(
                f"Circuit requires {circuit.num_qubits} qubits, exceeding topology "
                f"capacity {self.topology.num_qubits}."
            )
        for op in circuit.operations:
            if op.condition is not None or op.blocks:
                raise ValidationError(
                    f"PulseLoweringCompiler does not support classical control flow "
                    f"or conditioned op {op.name!r}."
                )
            if op.kraus is not None or op.name in _UNSUPPORTED_PULSE_OPS:
                raise ValidationError(
                    f"PulseLoweringCompiler does not support non-unitary/control "
                    f"operation {op.name!r}."
                )
            if len(op.qubits) > 2 and op.name != "barrier":
                raise ValidationError(
                    f"PulseLoweringCompiler supports <= 2-qubit gates; got {op.name} "
                    f"on {op.qubits}."
                )

    def _candidate_layouts(self, circuit: Circuit) -> list[dict[int, int]]:
        n_log = circuit.num_qubits
        n_phys = self.topology.num_qubits
        if n_log == 0:
            return [{}]

        adj = self.topology.adjacency()
        # Rank physical qubits by coherence & 1Q error quality
        phys_score = {
            p: (
                -self.topology.get_1q_error(p)
                + 1e-6 * min(self.topology.get_t1(p), self.topology.get_t2(p))
                + 1e-3 * len(adj[p])
            )
            for p in range(n_phys)
        }
        ranked_phys = sorted(range(n_phys), key=lambda p: phys_score[p], reverse=True)

        # Interaction counts on logical qubits
        pair_weights: dict[tuple[int, int], int] = {}
        log_deg: dict[int, int] = {q: 0 for q in range(n_log)}
        for op in circuit.operations:
            if len(op.qubits) == 2 and op.name != "barrier":
                a, b = op.qubits
                pair = (min(a, b), max(a, b))
                pair_weights[pair] = pair_weights.get(pair, 0) + 1
                log_deg[a] += 1
                log_deg[b] += 1

        candidates: list[dict[int, int]] = []
        # Candidate 0: greedy noise-aware connected placement
        if pair_weights and self.topology.coupling_edges:
            top_pair = max(pair_weights.items(), key=lambda kv: kv[1])[0]
            best_edge = min(
                self.topology.coupling_edges,
                key=lambda e: (
                    self.topology.get_2q_error(e[0], e[1])
                    + self.topology.get_1q_error(e[0])
                    + self.topology.get_1q_error(e[1])
                ),
            )
            layout_greedy: dict[int, int] = {}
            used_phys: set[int] = set()
            l0, l1 = top_pair
            if log_deg[l0] >= log_deg[l1]:
                p0, p1 = (
                    (best_edge[0], best_edge[1])
                    if phys_score[best_edge[0]] >= phys_score[best_edge[1]]
                    else (best_edge[1], best_edge[0])
                )
            else:
                p0, p1 = (
                    (best_edge[1], best_edge[0])
                    if phys_score[best_edge[0]] >= phys_score[best_edge[1]]
                    else (best_edge[0], best_edge[1])
                )
            layout_greedy[l0] = p0
            layout_greedy[l1] = p1
            used_phys.update({p0, p1})

            remaining_log = sorted(
                (q for q in range(n_log) if q not in layout_greedy),
                key=lambda q: log_deg[q],
                reverse=True,
            )
            for lq in remaining_log:
                # Prefer physical qubits adjacent to already-mapped neighbors of lq
                mapped_nbrs = [
                    layout_greedy[other]
                    for other in range(n_log)
                    if other in layout_greedy and (min(lq, other), max(lq, other)) in pair_weights
                ]
                best_p = None
                best_val = -float("inf")
                for p in ranked_phys:
                    if p in used_phys:
                        continue
                    adj_bonus = sum(
                        (1.0 - self.topology.get_2q_error(p, mp))
                        for mp in mapped_nbrs
                        if mp in adj[p]
                    )
                    val = 10.0 * adj_bonus + phys_score[p]
                    if val > best_val:
                        best_val = val
                        best_p = p
                assert best_p is not None
                layout_greedy[lq] = best_p
                used_phys.add(best_p)
            candidates.append(layout_greedy)

        # Candidate 1: quality-ranked placement
        candidates.append({q: ranked_phys[q] for q in range(n_log)})
        # Candidate 2: identity placement
        candidates.append({q: q for q in range(n_log)})
        return candidates

    def _route_with_layout(
        self,
        circuit: Circuit,
        initial_layout: dict[int, int],
    ) -> tuple[Circuit, dict[int, int], int]:
        n_phys = self.topology.num_qubits
        adj = self.topology.adjacency()
        dist = self.topology.distance_matrix(error_weight=0.5)

        layout = dict(initial_layout)
        inv_layout = {p: logical for logical, p in layout.items()}
        ops = list(circuit.operations)
        for op_chk in ops:
            if len(op_chk.qubits) == 2 and op_chk.name != "barrier":
                pu_c, pv_c = layout[op_chk.qubits[0]], layout[op_chk.qubits[1]]
                if not math.isfinite(dist[pu_c, pv_c]):
                    raise ValidationError(
                        f"HardwareTopology '{self.topology.name}' is disconnected "
                        f"between physical qubits {pu_c} and {pv_c}."
                    )
        routed_ops: list[Operation] = []
        decay = np.ones(n_phys, dtype=np.float64)
        swap_count = 0
        idx = 0
        stagnant = 0
        max_stagnant = max(12, 4 * n_phys)

        while idx < len(ops):
            op = ops[idx]
            if len(op.qubits) <= 1 or op.name == "barrier":
                mapped_q = tuple(layout[q] for q in op.qubits)
                routed_ops.append(
                    Operation(
                        op.name,
                        mapped_q,
                        op.params,
                        op.clbits,
                        op.matrix,
                        op.kraus,
                        op.condition,
                        op.blocks,
                    )
                )
                idx += 1
                continue

            u_log, v_log = op.qubits
            pu, pv = layout[u_log], layout[v_log]
            if pv in adj[pu]:
                routed_ops.append(
                    Operation(
                        op.name,
                        (pu, pv),
                        op.params,
                        op.clbits,
                        op.matrix,
                        op.kraus,
                        op.condition,
                        op.blocks,
                    )
                )
                idx += 1
                stagnant = 0
                decay[:] = 1.0
                continue

            if not math.isfinite(dist[pu, pv]):
                raise ValidationError(
                    f"HardwareTopology '{self.topology.name}' is disconnected between "
                    f"physical qubits {pu} and {pv}."
                )

            # Collect lookahead 2Q gates
            lookahead: list[tuple[int, int]] = []
            for j in range(idx + 1, min(len(ops), idx + 16)):
                if len(ops[j].qubits) == 2 and ops[j].name != "barrier":
                    lookahead.append((ops[j].qubits[0], ops[j].qubits[1]))

            # Release valve if heuristic stalls
            if stagnant >= max_stagnant:
                # BFS shortest path from pu to pv
                parent: dict[int, int | None] = {pu: None}
                q_bfs: deque[int] = deque([pu])
                while q_bfs:
                    curr = q_bfs.popleft()
                    if curr == pv:
                        break
                    for nxt in adj[curr]:
                        if nxt not in parent:
                            parent[nxt] = curr
                            q_bfs.append(nxt)
                path: list[int] = []
                cur: int | None = pv
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                best_edge = (path[0], path[1])
                decay[:] = 1.0
                stagnant = 0
            else:
                cand_edges: list[tuple[int, int]] = []
                seen_e: set[tuple[int, int]] = set()
                for p_end in (pu, pv):
                    for nbr in adj[p_end]:
                        e = (min(p_end, nbr), max(p_end, nbr))
                        if e not in seen_e:
                            seen_e.add(e)
                            cand_edges.append(e)

                best_edge = cand_edges[0]
                best_score = float("inf")
                for a, b in cand_edges:
                    # Simulate swap(a, b)
                    la = inv_layout.get(a)
                    lb = inv_layout.get(b)
                    new_pu = b if pu == a else (a if pu == b else pu)
                    new_pv = b if pv == a else (a if pv == b else pv)
                    d_now = float(dist[new_pu, new_pv])
                    d_look = 0.0
                    if lookahead:
                        for lu, lv in lookahead:
                            p1 = layout[lu]
                            p2 = layout[lv]
                            p1_n = b if p1 == a else (a if p1 == b else p1)
                            p2_n = b if p2 == a else (a if p2 == b else p2)
                            d_look += float(dist[p1_n, p2_n])
                        d_look /= len(lookahead)
                    err_pen = -math.log(max(1.0 - self.topology.get_2q_error(a, b), 1e-12))
                    score = max(decay[a], decay[b]) * (d_now + 0.5 * d_look + 0.5 * err_pen)
                    if score < best_score:
                        best_score = score
                        best_edge = (a, b)
                    _ = (la, lb)
                stagnant += 1

            pa, pb = best_edge
            routed_ops.append(Operation("swap", (pa, pb)))
            swap_count += 1
            la = inv_layout.get(pa)
            lb = inv_layout.get(pb)
            if la is not None:
                layout[la] = pb
                inv_layout[pb] = la
            else:
                inv_layout.pop(pb, None)
            if lb is not None:
                layout[lb] = pa
                inv_layout[pa] = lb
            else:
                inv_layout.pop(pa, None)
            decay[pa] += 0.05
            decay[pb] += 0.05

        routed_circuit = Circuit(
            n_phys,
            operations=tuple(routed_ops),
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )
        return routed_circuit, layout, swap_count

    def _lower_to_native(self, routed: Circuit) -> Circuit:
        ops: list[Operation] = []
        h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

        def emit_cx(c: int, t: int) -> None:
            if self.native_basis == "ibm_ecr":
                ops.append(Operation("cx", (c, t)))
            else:
                _emit_1q_native(ops, t, h_mat, self.native_basis)
                ops.append(Operation("cz", (c, t)))
                _emit_1q_native(ops, t, h_mat, self.native_basis)

        def emit_ry(q: int, angle: float) -> None:
            if abs(angle) < 1e-15:
                return
            if self.native_basis == "cz_native":
                ops.append(Operation("ry", (q,), (angle,)))
            else:
                c_half = math.cos(angle / 2.0)
                s_half = math.sin(angle / 2.0)
                ry_mat = np.array([[c_half, -s_half], [s_half, c_half]], dtype=np.complex128)
                _emit_1q_native(ops, q, ry_mat, self.native_basis)

        for op in routed.operations:
            name = op.name
            if (
                op.condition is not None
                or op.blocks
                or op.kraus is not None
                or name in _UNSUPPORTED_PULSE_OPS
            ):
                raise ValidationError(f"Unsupported operation {name!r} in pulse lowering.")
            if name in {"measure", "reset", "barrier"}:
                ops.append(op)
                continue
            if name == "id":
                continue
            if name == "swap":
                a, b = op.qubits
                emit_cx(a, b)
                emit_cx(b, a)
                emit_cx(a, b)
                continue
            if name == "cx":
                emit_cx(op.qubits[0], op.qubits[1])
                continue
            if name == "cz":
                c, t = op.qubits
                if self.native_basis == "cz_native":
                    ops.append(Operation("cz", (c, t)))
                else:
                    _emit_1q_native(ops, t, h_mat, self.native_basis)
                    ops.append(Operation("cx", (c, t)))
                    _emit_1q_native(ops, t, h_mat, self.native_basis)
                continue
            if name == "cy":
                c, t = op.qubits
                ops.append(Operation("rz", (t,), (-math.pi / 2.0,)))
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (math.pi / 2.0,)))
                continue
            if name == "rzz":
                c, t = op.qubits
                theta = float(op.params[0].evaluate({}))
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (theta,)))
                emit_cx(c, t)
                continue
            if name == "rxx":
                c, t = op.qubits
                theta = float(op.params[0].evaluate({}))
                _emit_1q_native(ops, c, h_mat, self.native_basis)
                _emit_1q_native(ops, t, h_mat, self.native_basis)
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (theta,)))
                emit_cx(c, t)
                _emit_1q_native(ops, c, h_mat, self.native_basis)
                _emit_1q_native(ops, t, h_mat, self.native_basis)
                continue
            if name == "ryy":
                c, t = op.qubits
                theta = float(op.params[0].evaluate({}))
                rx_p = np.array([[1.0, -1.0j], [-1.0j, 1.0]], dtype=np.complex128) / math.sqrt(2.0)
                rx_m = np.array([[1.0, 1.0j], [1.0j, 1.0]], dtype=np.complex128) / math.sqrt(2.0)
                _emit_1q_native(ops, c, rx_p, self.native_basis)
                _emit_1q_native(ops, t, rx_p, self.native_basis)
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (theta,)))
                emit_cx(c, t)
                _emit_1q_native(ops, c, rx_m, self.native_basis)
                _emit_1q_native(ops, t, rx_m, self.native_basis)
                continue
            if name == "crz":
                c, t = op.qubits
                p0 = op.params[0]
                half = (float(p0.evaluate({})) if hasattr(p0, "evaluate") else float(p0)) / 2.0
                ops.append(Operation("rz", (t,), (half,)))
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (-half,)))
                emit_cx(c, t)
                continue
            if name == "cry":
                c, t = op.qubits
                p0 = op.params[0]
                half = (float(p0.evaluate({})) if hasattr(p0, "evaluate") else float(p0)) / 2.0
                emit_ry(t, half)
                emit_cx(c, t)
                emit_ry(t, -half)
                emit_cx(c, t)
                continue
            if name == "crx":
                c, t = op.qubits
                p0 = op.params[0]
                half = (float(p0.evaluate({})) if hasattr(p0, "evaluate") else float(p0)) / 2.0
                _emit_1q_native(ops, t, h_mat, self.native_basis)
                ops.append(Operation("rz", (t,), (half,)))
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (-half,)))
                emit_cx(c, t)
                _emit_1q_native(ops, t, h_mat, self.native_basis)
                continue
            if name == "cp":
                c, t = op.qubits
                p0 = op.params[0]
                half = (float(p0.evaluate({})) if hasattr(p0, "evaluate") else float(p0)) / 2.0
                ops.append(Operation("rz", (c,), (half,)))
                ops.append(Operation("rz", (t,), (half,)))
                emit_cx(c, t)
                ops.append(Operation("rz", (t,), (-half,)))
                emit_cx(c, t)
                continue
            if name == "ch":
                c, t = op.qubits
                emit_ry(t, math.pi / 4.0)
                emit_cx(c, t)
                emit_ry(t, -math.pi / 4.0)
                continue
            if len(op.qubits) == 1:
                if self.native_basis == "cz_native" and name in {"rx", "ry"}:
                    p0 = op.params[0]
                    theta = float(p0.evaluate({})) if hasattr(p0, "evaluate") else float(p0)
                    theta = math.remainder(theta, 2.0 * math.pi)
                    if abs(theta) >= 1e-12:
                        ops.append(Operation(name, op.qubits, (theta,)))
                elif (self.native_basis == "ibm_ecr" and name in {"rz", "sx", "x"}) or (
                    self.native_basis == "cz_native" and name == "rz"
                ):
                    ops.append(op)
                else:
                    u1 = _op_1q_unitary(op)
                    _emit_1q_native(ops, op.qubits[0], u1, self.native_basis)
                continue
            raise ValidationError(f"Unsupported gate {name!r} in pulse lowering.")

        return Circuit(
            routed.num_qubits,
            operations=tuple(ops),
            num_clbits=routed.num_clbits,
            global_phase=routed.global_phase,
        )

    def _schedule_pulses(self, native_circuit: Circuit) -> PulseSchedule:
        n_phys = self.topology.num_qubits
        qubit_ready = [0.0] * n_phys
        dur_1q = self.topology.single_qubit_duration_ns
        dur_2q = self.topology.two_qubit_duration_ns
        insts: list[PulseInstruction] = []

        for op in native_circuit.operations:
            name = op.name
            if op.condition is not None or op.blocks or op.kraus is not None:
                raise ValidationError(
                    f"Unsupported control/Kraus operation {name!r} in pulse scheduling."
                )
            if name == "id":
                continue
            if name == "barrier":
                qs = op.qubits if op.qubits else tuple(range(n_phys))
                t_sync = max(qubit_ready[q] for q in qs)
                for q in qs:
                    qubit_ready[q] = t_sync
                continue
            if name == "rz":
                q = op.qubits[0]
                theta = float(op.params[0].evaluate({}))
                t0 = qubit_ready[q]
                insts.append(
                    PulseInstruction(
                        channel=f"d{q}",
                        start_ns=t0,
                        duration_ns=0.0,
                        envelope="FrameChange",
                        params={"phase": -theta},
                        qubits=(q,),
                        gate_name="rz",
                    )
                )
                continue
            if name in {"sx", "x"}:
                q = op.qubits[0]
                t0 = qubit_ready[q]
                amp = 0.25 if name == "sx" else 0.50
                insts.append(
                    PulseInstruction(
                        channel=f"d{q}",
                        start_ns=t0,
                        duration_ns=dur_1q,
                        envelope="GaussianDRAG",
                        params={"amp": amp, "sigma_ns": dur_1q / 4.0, "beta": 0.5},
                        qubits=(q,),
                        gate_name=name,
                    )
                )
                qubit_ready[q] = t0 + dur_1q
                continue
            if name in {"rx", "ry"}:
                q = op.qubits[0]
                theta = math.remainder(float(op.params[0].evaluate({})), 2.0 * math.pi)
                if abs(theta) < 1e-12:
                    continue
                t0 = qubit_ready[q]
                amp = 0.5 * (theta / math.pi)
                phase = 0.0 if name == "rx" else math.pi / 2.0
                insts.append(
                    PulseInstruction(
                        channel=f"d{q}",
                        start_ns=t0,
                        duration_ns=dur_1q,
                        envelope="GaussianDRAG",
                        params={"amp": amp, "sigma_ns": dur_1q / 4.0, "beta": 0.5, "phase": phase},
                        qubits=(q,),
                        gate_name=name,
                    )
                )
                qubit_ready[q] = t0 + dur_1q
                continue
            if name in {"cx", "cz"}:
                q0, q1 = op.qubits
                t0 = max(qubit_ready[q0], qubit_ready[q1])
                rf = min(0.15 * dur_2q, 30.0)
                insts.append(
                    PulseInstruction(
                        channel=f"u{q0}_{q1}",
                        start_ns=t0,
                        duration_ns=dur_2q,
                        envelope="CosineTapered",
                        params={"amp": 0.35, "risefall_ns": rf},
                        qubits=(q0, q1),
                        gate_name=name,
                    )
                )
                if name == "cx":
                    insts.append(
                        PulseInstruction(
                            channel=f"d{q1}",
                            start_ns=t0,
                            duration_ns=dur_2q,
                            envelope="Square",
                            params={"amp": 0.10},
                            qubits=(q1,),
                            gate_name="ecr_rotary",
                        )
                    )
                qubit_ready[q0] = t0 + dur_2q
                qubit_ready[q1] = t0 + dur_2q
                continue
            if name == "reset":
                q = op.qubits[0]
                t0 = qubit_ready[q]
                insts.append(
                    PulseInstruction(
                        channel=f"d{q}",
                        start_ns=t0,
                        duration_ns=dur_2q,
                        envelope="Square",
                        params={"amp": 0.20},
                        qubits=(q,),
                        gate_name="reset",
                    )
                )
                qubit_ready[q] = t0 + dur_2q
                continue
            if name == "measure":
                q = op.qubits[0]
                t0 = qubit_ready[q]
                meas_dur = max(dur_2q, 300.0)
                insts.append(
                    PulseInstruction(
                        channel=f"m{q}",
                        start_ns=t0,
                        duration_ns=meas_dur,
                        envelope="Acquire",
                        params={"amp": 0.25},
                        qubits=(q,),
                        gate_name="measure",
                    )
                )
                qubit_ready[q] = t0 + meas_dur
                continue
            raise ValidationError(f"Unsupported native operation {name!r} in pulse scheduling.")

        return PulseSchedule(
            instructions=tuple(insts),
            num_qubits=n_phys,
            native_basis=self.native_basis,
        )

    def _estimate_fidelity(
        self,
        native_circuit: Circuit,
        schedule: PulseSchedule,
    ) -> tuple[float, float, float]:
        gate_fid = 1.0
        active_qubits: set[int] = set()
        busy_ns: dict[int, float] = {q: 0.0 for q in range(self.topology.num_qubits)}

        for op in native_circuit.operations:
            for q in op.qubits:
                active_qubits.add(q)
            if op.name in {"rz", "barrier", "id", "measure", "reset"}:
                continue
            if len(op.qubits) == 1:
                q = op.qubits[0]
                gate_fid *= max(0.0, 1.0 - self.topology.get_1q_error(q))
                busy_ns[q] += self.topology.single_qubit_duration_ns
            elif len(op.qubits) == 2:
                u, v = op.qubits
                gate_fid *= max(0.0, 1.0 - self.topology.get_2q_error(u, v))
                busy_ns[u] += self.topology.two_qubit_duration_ns
                busy_ns[v] += self.topology.two_qubit_duration_ns
            else:
                raise ValidationError(
                    f"Unsupported operation arity ({len(op.qubits)} qubits) for "
                    f"{op.name!r} in fidelity estimation."
                )

        makespan = schedule.total_duration_ns
        decoh = 1.0
        for q in active_qubits:
            t1 = self.topology.get_t1(q)
            t2 = self.topology.get_t2(q)
            idle = max(0.0, makespan - busy_ns[q])
            # T1 amplitude damping over total active makespan + T2 dephasing over idle windows
            decoh *= math.exp(-makespan / (2.0 * t1) - idle / t2)

        return float(gate_fid), float(decoh), float(gate_fid * decoh)

    @staticmethod
    def _pre_decompose_extended(circuit: Circuit) -> Circuit:
        """Decompose standard composite gates (iswap, ccx, cswap) into 1Q+CX before routing."""
        needs_decomp = any(op.name in ("iswap", "ccx", "cswap") for op in circuit.operations)
        if not needs_decomp:
            return circuit
        new_ops: list[Operation] = []

        def _append_ccx(c0: int, c1: int, t: int) -> None:
            new_ops.extend(
                [
                    Operation("h", (t,)),
                    Operation("cx", (c1, t)),
                    Operation("tdg", (t,)),
                    Operation("cx", (c0, t)),
                    Operation("t", (t,)),
                    Operation("cx", (c1, t)),
                    Operation("tdg", (t,)),
                    Operation("cx", (c0, t)),
                    Operation("t", (c1,)),
                    Operation("t", (t,)),
                    Operation("cx", (c0, c1)),
                    Operation("h", (t,)),
                    Operation("t", (c0,)),
                    Operation("tdg", (c1,)),
                    Operation("cx", (c0, c1)),
                ]
            )

        for op in circuit.operations:
            if op.name == "iswap":
                a, b = op.qubits
                new_ops.extend(
                    [
                        Operation("s", (a,)),
                        Operation("s", (b,)),
                        Operation("h", (a,)),
                        Operation("cx", (a, b)),
                        Operation("cx", (b, a)),
                        Operation("h", (b,)),
                    ]
                )
            elif op.name == "ccx":
                _append_ccx(op.qubits[0], op.qubits[1], op.qubits[2])
            elif op.name == "cswap":
                c0, a, b = op.qubits
                new_ops.append(Operation("cx", (b, a)))
                _append_ccx(c0, a, b)
                new_ops.append(Operation("cx", (b, a)))
            else:
                new_ops.append(op)
        return Circuit(
            circuit.num_qubits,
            tuple(new_ops),
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )

    def compile(
        self,
        circuit: Circuit,
        *,
        initial_layout: Mapping[int, int] | None = None,
    ) -> PulseCompilationReport:
        if isinstance(circuit, Circuit):
            circuit = self._pre_decompose_extended(circuit)
        self._validate_circuit(circuit)

        if initial_layout is not None:
            if not isinstance(initial_layout, Mapping):
                raise ValidationError(
                    f"initial_layout must be a mapping; got {type(initial_layout).__name__}."
                )
            if len(initial_layout) != circuit.num_qubits:
                raise ValidationError(
                    f"initial_layout must map all {circuit.num_qubits} logical "
                    f"qubits; got {len(initial_layout)}."
                )
            layout_dict: dict[int, int] = {}
            used_phys: set[int] = set()
            for lq, pq in initial_layout.items():
                l_idx = _validate_int(lq, "initial_layout logical qubit", minimum=0)
                p_idx = _validate_int(pq, "initial_layout physical qubit", minimum=0)
                if l_idx >= circuit.num_qubits:
                    raise ValidationError(
                        f"Logical qubit {l_idx} out of range [0, {circuit.num_qubits})."
                    )
                if p_idx >= self.topology.num_qubits:
                    raise ValidationError(
                        f"Physical qubit {p_idx} out of range [0, {self.topology.num_qubits})."
                    )
                if p_idx in used_phys:
                    raise ValidationError(f"Duplicate physical qubit {p_idx} in initial_layout.")
                used_phys.add(p_idx)
                layout_dict[l_idx] = p_idx
            candidates = [layout_dict]
        else:
            candidates = self._candidate_layouts(circuit)

        best_report: PulseCompilationReport | None = None
        last_error: ValidationError | None = None
        for cand in candidates:
            try:
                routed, final_layout, swap_count = self._route_with_layout(circuit, cand)
            except ValidationError as exc:
                last_error = exc
                continue
            native_circ = self._lower_to_native(routed)
            schedule = self._schedule_pulses(native_circ)
            gate_fid, decoh, est_fid = self._estimate_fidelity(native_circ, schedule)

            gate_counts: dict[str, int] = {}
            for op in native_circ.operations:
                gate_counts[op.name] = gate_counts.get(op.name, 0) + 1
            pulse_counts: dict[str, int] = {}
            for inst in schedule.instructions:
                pulse_counts[inst.envelope] = pulse_counts.get(inst.envelope, 0) + 1

            report = PulseCompilationReport(
                compiled_circuit=native_circ,
                schedule=schedule,
                initial_layout=dict(cand),
                final_layout=final_layout,
                swap_count=swap_count,
                native_basis=self.native_basis,
                total_duration_ns=schedule.total_duration_ns,
                gate_fidelity=gate_fid,
                decoherence_factor=decoh,
                estimated_fidelity=est_fid,
                gate_counts=gate_counts,
                pulse_counts=pulse_counts,
            )
            if (
                best_report is None
                or report.estimated_fidelity > best_report.estimated_fidelity + 1e-12
            ):
                best_report = report

        if best_report is None:
            if last_error is not None:
                raise last_error
            raise ValidationError("No valid hardware layout found for pulse compilation.")
        return best_report


__all__ = [
    "HardwareTopology",
    "PulseCompilationReport",
    "PulseInstruction",
    "PulseLoweringCompiler",
    "PulseSchedule",
]
