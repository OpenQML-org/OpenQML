"""Cross-framework pulse-level lowering, noise-aware mapping, and OpenPulse QASM3 export."""

from __future__ import annotations

import cmath
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Literal

import numpy as np

from ..compute.kernel import get_compute_kernel, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation
from ..ir.parameters import Expression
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
SchedulingMode = Literal["asap", "alap"]

_SUPPORTED_BASES = frozenset({"ibm_ecr", "cz_native"})
_SUPPORTED_ENVELOPES = frozenset(
    {"GaussianDRAG", "Square", "CosineTapered", "FrameChange", "Acquire"}
)
_SUPPORTED_SCHEDULING_MODES = frozenset({"asap", "alap"})

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi


def _validate_int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is int:
        if value < minimum:
            raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_positive_float(value: object, name: str) -> float:
    if type(value) is float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValidationError(f"{name} must be finite and > 0; got {value}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a real number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"{name} must be finite and > 0; got {fval}.")
    return fval


def _validate_error_rate(value: object, name: str) -> float:
    if type(value) is float:
        if not math.isfinite(value) or not (0.0 <= value < 1.0):
            raise ValidationError(f"{name} must be finite and in [0, 1); got {value}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a real number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval < 1.0):
        raise ValidationError(f"{name} must be finite and in [0, 1); got {fval}.")
    return fval


def _eval_param_float(param: object) -> float:
    t = type(param)
    if t is Expression:
        if param.op is None and not param.terms:
            return param.constant
        return float(param.evaluate({}))
    if t is float:
        return param
    if t is int:
        return float(param)
    if hasattr(param, "evaluate"):
        return float(param.evaluate({}))
    return float(param)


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


def _cached_gaussian_drag_template(n_samples, sigma_samples):
    return get_compute_kernel()._waveform_table(
        "GaussianDRAG",
        (n_samples, sigma_samples),
        lambda: _build_gaussian_drag_template(n_samples, sigma_samples),
    )


def _build_gaussian_drag_template(
    n_samples: int,
    sigma_samples: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only normalized Gaussian and derivative envelopes."""
    t = (np.arange(n_samples, dtype=np.float64) + 0.5) - 0.5 * n_samples
    inv_sigma = 1.0 / sigma_samples
    scaled = t * inv_sigma
    gauss = np.exp(-0.5 * (scaled * scaled))
    deriv = -(scaled * inv_sigma) * gauss
    gauss.setflags(write=False)
    deriv.setflags(write=False)
    return gauss, deriv


def _cached_cosine_tapered_template(n_samples, risefall_samples):
    return get_compute_kernel()._waveform_table(
        "CosineTapered",
        (n_samples, risefall_samples),
        lambda: _build_cosine_tapered_template(n_samples, risefall_samples),
    )


def _build_cosine_tapered_template(
    n_samples: int,
    risefall_samples: float,
) -> np.ndarray:
    """Return cached read-only flat-top cosine-tapered envelope."""
    env = np.ones(n_samples, dtype=np.float64)
    rf = min(risefall_samples, 0.5 * n_samples)
    if rf > 0.0:
        n_edge = int(math.floor(rf))
        if n_edge > 0:
            t_edge = np.arange(n_edge, dtype=np.float64) + 0.5
            ramp = 0.5 * (1.0 - np.cos((math.pi / rf) * t_edge))
            env[:n_edge] = ramp
            env[n_samples - n_edge :] = ramp[::-1]
    env.setflags(write=False)
    return env


def _cached_square_template(n_samples):
    return get_compute_kernel()._waveform_table(
        "Square", (n_samples,), lambda: _build_square_template(n_samples)
    )


def _build_square_template(n_samples: int) -> np.ndarray:
    """Return cached read-only unit square envelope."""
    env = np.ones(n_samples, dtype=np.float64)
    env.setflags(write=False)
    return env


def clear_waveform_cache() -> None:
    """Clear the active compute kernel's normalized pulse templates only."""
    get_compute_kernel()._clear_waveform_cache()


def waveform_cache_info() -> dict[str, dict[str, int | None]]:
    """Return per-envelope statistics within the active shared cache budget."""
    return get_compute_kernel()._waveform_cache_info()


def _sample_count(duration, dt):
    samples = duration / dt
    if not math.isfinite(samples):
        raise ResourceError("Pulse sampling grid exceeds addressable workspace.")
    return int(round(samples))


def _waveform_workspace(inst, n_samples):
    # Complex output plus the peak simultaneously live float64 envelope
    # arrays/temporaries. Cached templates still occupy host memory.
    if inst.envelope == "GaussianDRAG":
        return 64 * n_samples
    if inst.envelope == "CosineTapered":
        return 48 * n_samples
    return 24 * n_samples


def _check_waveform_workspace(required, budget):
    if required > budget or required > np.iinfo(np.intp).max:
        raise ResourceError("Pulse waveform samples exceed the working-memory budget.")


def synthesize_instruction_waveform(
    inst: PulseInstruction,
    *,
    dt_ns: float = 0.25,
    frame_phase: float = 0.0,
    max_memory_mb: float | None = None,
) -> np.ndarray:
    """Synthesize complex IQ samples under the active or explicit workspace budget."""
    dt = _validate_positive_float(dt_ns, "dt_ns")
    if inst.envelope == "FrameChange" or inst.duration_ns <= 0.0:
        return np.empty(0, dtype=np.complex128)
    n_samples = _sample_count(inst.duration_ns, dt)
    if n_samples <= 0:
        return np.empty(0, dtype=np.complex128)
    _check_waveform_workspace(
        _waveform_workspace(inst, n_samples), resolve_memory_budget_bytes(max_memory_mb)
    )
    return _render_waveform(inst, dt, frame_phase, n_samples)


def _render_waveform(inst, dt, frame_phase, n_samples):
    params = inst.params
    amp = params.get("amp", 0.0)
    phase = params.get("phase", 0.0) + frame_phase
    scale = amp * cmath.exp(1.0j * phase)

    env_kind = inst.envelope
    if env_kind == "GaussianDRAG":
        sigma_ns = params.get("sigma_ns", inst.duration_ns * 0.25)
        sigma_samples = max(sigma_ns / dt, 1e-9)
        beta = params.get("beta", 0.0)
        gauss, deriv = _cached_gaussian_drag_template(n_samples, sigma_samples)
        if beta == 0.0:
            return scale * gauss
        out = np.empty(n_samples, dtype=np.complex128)
        out.real = gauss
        out.imag = beta * deriv
        out *= scale
        return out
    if env_kind == "CosineTapered":
        rf_ns = params.get("risefall_ns", min(0.15 * inst.duration_ns, 30.0))
        rf_samples = max(rf_ns / dt, 0.0)
        base = _cached_cosine_tapered_template(n_samples, rf_samples)
        return scale * base
    if env_kind in ("Square", "Acquire"):
        base = _cached_square_template(n_samples)
        return scale * base
    raise ValidationError(f"Unsupported pulse envelope {env_kind!r}.")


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
    _adj_tuple: tuple[frozenset[int], ...] = field(init=False, repr=False, compare=False)
    _edge_err_pen: dict[tuple[int, int], float] = field(init=False, repr=False, compare=False)
    _dist_cache: dict[float, np.ndarray] = field(init=False, repr=False, compare=False)
    _dist_list_cache: dict[float, list[list[float]]] = field(init=False, repr=False, compare=False)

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
            pair = (u, v) if u < v else (v, u)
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
                pair = (u, v) if u < v else (v, u)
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

        adj_sets: list[set[int]] = [set() for _ in range(n)]
        for u, v in canonical_edges:
            adj_sets[u].add(v)
            adj_sets[v].add(u)
        object.__setattr__(self, "_adj_tuple", tuple(frozenset(s) for s in adj_sets))

        tq_map: dict[tuple[int, int], float] = self.two_qubit_errors  # type: ignore[assignment]
        err_pen = {
            pair: -math.log(max(1.0 - err, 1e-12)) if err > 0.0 else 0.0
            for pair, err in tq_map.items()
        }
        object.__setattr__(self, "_edge_err_pen", err_pen)
        object.__setattr__(self, "_dist_cache", {})
        object.__setattr__(self, "_dist_list_cache", {})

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
        return {q: set(nbrs) for q, nbrs in enumerate(self._adj_tuple)}

    def has_edge(self, u: int, v: int) -> bool:
        pair = (u, v) if u < v else (v, u)
        return pair in self.two_qubit_errors

    def get_1q_error(self, q: int) -> float:
        return float(self.single_qubit_errors[q])

    def get_2q_error(self, u: int, v: int) -> float:
        pair = (u, v) if u < v else (v, u)
        if pair not in self.two_qubit_errors:
            raise ValidationError(f"Edge ({u}, {v}) is not in coupling_edges.")
        return float(self.two_qubit_errors[pair])

    def get_t1(self, q: int) -> float:
        return float(self.t1_ns[q])

    def get_t2(self, q: int) -> float:
        return float(self.t2_ns[q])

    def _compute_distance_matrix(self, ew: float) -> np.ndarray:
        cached = self._dist_cache.get(ew)
        if cached is not None:
            return cached
        n = self.num_qubits
        dist = np.full((n, n), float("inf"), dtype=np.float64)
        np.fill_diagonal(dist, 0.0)
        err_pen = self._edge_err_pen
        one_minus_ew = 1.0 - ew
        for pair in self.coupling_edges:
            u, v = pair
            infid = err_pen[pair]
            w = one_minus_ew + ew * (1.0 + 10.0 * infid)
            dist[u, v] = w
            dist[v, u] = w
        for k in range(n):
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        self._dist_cache[ew] = dist
        return dist

    def _distance_matrix_list(self, ew: float) -> list[list[float]]:
        cached = self._dist_list_cache.get(ew)
        if cached is not None:
            return cached
        dist_list: list[list[float]] = self._compute_distance_matrix(ew).tolist()
        self._dist_list_cache[ew] = dist_list
        return dist_list

    def distance_matrix(self, *, error_weight: float = 0.0) -> np.ndarray:
        """All-pairs shortest-path distances (hop count or noise-weighted)."""
        if isinstance(error_weight, bool) or not isinstance(error_weight, Real):
            raise ValidationError(
                f"error_weight must be a real number in [0, 1]; got {error_weight!r}."
            )
        ew = float(error_weight)
        if not math.isfinite(ew) or not (0.0 <= ew <= 1.0):
            raise ValidationError(f"error_weight must be finite and in [0, 1]; got {ew}.")
        return self._compute_distance_matrix(ew).copy()


@dataclass(frozen=True, slots=True)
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
        if type(self.channel) is not str or not self.channel:
            if not isinstance(self.channel, str) or not self.channel:
                raise ValidationError("PulseInstruction.channel must be a non-empty string.")
        if self.envelope not in _SUPPORTED_ENVELOPES:
            raise ValidationError(
                f"envelope must be one of {sorted(_SUPPORTED_ENVELOPES)}; got {self.envelope!r}."
            )
        raw_start = self.start_ns
        if type(raw_start) is float:
            start = raw_start
        elif isinstance(raw_start, bool) or not isinstance(raw_start, Real):
            raise ValidationError(f"start_ns must be a finite real number >= 0; got {raw_start!r}.")
        else:
            start = float(raw_start)

        raw_dur = self.duration_ns
        if type(raw_dur) is float:
            dur = raw_dur
        elif isinstance(raw_dur, bool) or not isinstance(raw_dur, Real):
            raise ValidationError(
                f"duration_ns must be a finite real number >= 0; got {raw_dur!r}."
            )
        else:
            dur = float(raw_dur)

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
            if type(v) is float:
                fv = v
            elif isinstance(v, bool) or not isinstance(v, Real):
                raise ValidationError(
                    f"PulseInstruction.params[{k!r}] must be a finite real number; got {v!r}."
                )
            else:
                fv = float(v)
            if not math.isfinite(fv):
                raise ValidationError(f"PulseInstruction.params[{k!r}] must be finite; got {fv}.")
            clean_params[k if type(k) is str else str(k)] = fv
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


_OBJ_NEW = object.__new__
_OBJ_SETATTR = object.__setattr__


def _make_instruction(
    channel: str,
    start_ns: float,
    duration_ns: float,
    envelope: EnvelopeKind,
    params: dict[str, float],
    qubits: tuple[int, ...],
    gate_name: str,
) -> PulseInstruction:
    """Fast internal constructor for pre-validated pulse instructions."""
    inst = _OBJ_NEW(PulseInstruction)
    _set = _OBJ_SETATTR
    _set(inst, "channel", channel)
    _set(inst, "start_ns", start_ns)
    _set(inst, "duration_ns", duration_ns)
    _set(inst, "envelope", envelope)
    _set(inst, "params", params)
    _set(inst, "qubits", qubits)
    _set(inst, "gate_name", gate_name)
    return inst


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
        return max(inst.start_ns + inst.duration_ns for inst in self.instructions)

    def channels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(inst.channel for inst in self.instructions))

    def channel_instructions(self, channel: str) -> tuple[PulseInstruction, ...]:
        return tuple(inst for inst in self.instructions if inst.channel == channel)

    def virtual_z_phases(self) -> dict[str, float]:
        """Compute total accumulated virtual-Z frame phase per channel in O(G)."""
        phases: dict[str, float] = {}
        for inst in self.instructions:
            if inst.envelope == "FrameChange":
                ch = inst.channel
                phases[ch] = phases.get(ch, 0.0) + inst.params.get("phase", 0.0)
        return phases

    def validate_schedule(
        self,
        *,
        max_amplitude: float = 1.0,
        atol: float = 1e-9,
    ) -> dict[str, object]:
        """Validate channel timeline overlaps and amplitude bounds using vectorized checks."""
        max_amp = _validate_positive_float(max_amplitude, "max_amplitude")
        if isinstance(atol, bool) or not isinstance(atol, Real) or float(atol) < 0.0:
            raise ValidationError(f"atol must be a finite real number >= 0; got {atol!r}.")
        tol = float(atol)

        by_channel_times: dict[str, list[tuple[float, float, int]]] = {}
        by_channel_amps: dict[str, list[tuple[float, int]]] = {}
        for idx, inst in enumerate(self.instructions):
            ch = inst.channel
            if inst.duration_ns > 0.0:
                by_channel_times.setdefault(ch, []).append(
                    (inst.start_ns, inst.start_ns + inst.duration_ns, idx)
                )
            if inst.envelope != "FrameChange":
                amp = inst.params.get("amp", 0.0)
                by_channel_amps.setdefault(ch, []).append((amp, idx))

        overlaps: list[tuple[str, int, int]] = []
        for ch, spans in by_channel_times.items():
            if len(spans) < 2:
                continue
            arr = np.asarray(spans, dtype=np.float64)
            order = np.argsort(arr[:, 0], kind="mergesort")
            sorted_arr = arr[order]
            starts = sorted_arr[:, 0]
            ends = sorted_arr[:, 1]
            running_max_end = np.maximum.accumulate(ends[:-1])
            bad = np.flatnonzero(starts[1:] < running_max_end - tol)
            if bad.size > 0:
                orig_idx = sorted_arr[:, 2].astype(np.int64)
                for pos in bad:
                    i_pos = int(pos)
                    prev_i = int(orig_idx[i_pos])
                    curr_i = int(orig_idx[i_pos + 1])
                    overlaps.append((ch, prev_i, curr_i))

        amplitude_clips: list[tuple[str, int, float]] = []
        for ch, amp_list in by_channel_amps.items():
            amps = np.fromiter((a for a, _ in amp_list), dtype=np.float64, count=len(amp_list))
            clipped = np.flatnonzero(np.abs(amps) > max_amp + tol)
            if clipped.size > 0:
                for pos in clipped:
                    a_val, inst_idx = amp_list[int(pos)]
                    amplitude_clips.append((ch, inst_idx, float(a_val)))

        return {
            "valid": not overlaps and not amplitude_clips,
            "overlaps": overlaps,
            "amplitude_clips": amplitude_clips,
        }

    def synthesize_waveforms(
        self,
        *,
        dt_ns: float = 0.25,
        apply_virtual_z: bool = True,
        max_memory_mb: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Synthesize per-channel IQ samples, admitting resident output and pulse workspace."""
        dt = _validate_positive_float(dt_ns, "dt_ns")
        if not self.instructions:
            return {}
        total_samples = _sample_count(self.total_duration_ns, dt)
        channels = self.channels()
        budget = resolve_memory_budget_bytes(max_memory_mb)
        output_bytes = total_samples * len(channels) * np.dtype(np.complex128).itemsize
        _check_waveform_workspace(output_bytes, budget)

        # Count the original pulse samples, not just the clipped output slice.
        # Rounding start and duration independently can overshoot the grid by
        # one sample. Clipping must not change the shape of the pulse itself.
        scratch = 0
        for inst in self.instructions:
            if inst.envelope == "FrameChange":
                continue
            if _sample_count(inst.start_ns, dt) < total_samples:
                scratch = max(
                    scratch, _waveform_workspace(inst, _sample_count(inst.duration_ns, dt))
                )
        _check_waveform_workspace(output_bytes + scratch, budget)
        buffers = {ch: np.zeros(total_samples, dtype=np.complex128) for ch in channels}
        frame_phases = {ch: 0.0 for ch in channels}
        ordered = sorted(
            range(len(self.instructions)),
            key=lambda i: (
                self.instructions[i].start_ns,
                0 if self.instructions[i].envelope == "FrameChange" else 1,
                i,
            ),
        )
        for idx in ordered:
            inst = self.instructions[idx]
            ch = inst.channel
            if inst.envelope == "FrameChange":
                if apply_virtual_z:
                    frame_phases[ch] += inst.params.get("phase", 0.0)
                continue
            start = _sample_count(inst.start_ns, dt)
            count = _sample_count(inst.duration_ns, dt)
            length = min(count, total_samples - start)
            if length <= 0:
                continue
            values = _render_waveform(inst, dt, frame_phases[ch], count)
            buffers[ch][start : start + length] += values[:length]
            # Do not keep the preceding pulse alive during the next render.
            del values
        return buffers

    def to_openpulse_qasm(self) -> str:
        """Export OpenQASM 3.0 + defcalgrammar 'openpulse' calibration & schedule text."""
        header: list[str] = [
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

        seen_channels: set[str] = set()
        emitted_defcals: set[tuple[str, tuple[int, ...]]] = set()
        defcal_lines: list[str] = []
        timeline_lines: list[str] = ["// Scheduled physical pulse timeline"]

        add_header = header.append
        add_defcal = defcal_lines.append
        add_time = timeline_lines.append
        native_basis = self.native_basis

        for inst in self.instructions:
            ch = inst.channel
            if ch not in seen_channels:
                seen_channels.add(ch)
                c0 = ch[0]
                if c0 == "d":
                    add_header(f"    frame {ch}_frame = newframe(d_port, 5.0e9, 0.0);")
                elif c0 == "u":
                    add_header(f"    frame {ch}_frame = newframe(u_port, 4.9e9, 0.0);")
                elif c0 == "m":
                    add_header(f"    frame {ch}_frame = newframe(m_port, 6.5e9, 0.0);")
                else:
                    raise ValidationError(f"Unsupported pulse channel prefix in {ch!r}.")

            env = inst.envelope
            params = inst.params
            start = inst.start_ns
            dur = inst.duration_ns
            end = start + dur
            gname_raw = inst.gate_name
            qubits = inst.qubits

            key = (gname_raw or env, qubits)
            if key not in emitted_defcals:
                emitted_defcals.add(key)
                q_str = ", ".join(f"${q}" for q in qubits)
                if env == "FrameChange":
                    add_defcal(f"defcal rz(angle[64] theta) {q_str} {{")
                    add_defcal(f"    shift_phase({ch}_frame, -theta);")
                    add_defcal("}")
                elif gname_raw in ("rx", "ry"):
                    pi_amp = params.get("pi_amp", 0.5)
                    sigma = params.get("sigma_ns", 8.75)
                    beta = params.get("beta", 0.5)
                    add_defcal(f"defcal {gname_raw}(angle[64] theta) {q_str} {{")
                    if gname_raw == "ry":
                        add_defcal(f"    shift_phase({ch}_frame, pi / 2);")
                    add_defcal(
                        f"    play({ch}_frame, "
                        f"gaussian_drag((theta / pi) * {pi_amp:.6f}, {dur:.2f}ns, "
                        f"{sigma:.2f}ns, {beta:.4f}));"
                    )
                    if gname_raw == "ry":
                        add_defcal(f"    shift_phase({ch}_frame, -pi / 2);")
                    add_defcal("}")
                elif env == "GaussianDRAG":
                    amp = params.get("amp", 0.25)
                    sigma = params.get("sigma_ns", 8.75)
                    beta = params.get("beta", 0.5)
                    gname = gname_raw or "x"
                    add_defcal(f"defcal {gname} {q_str} {{")
                    add_defcal(
                        f"    play({ch}_frame, "
                        f"gaussian_drag({amp:.6f}, {dur:.2f}ns, "
                        f"{sigma:.2f}ns, {beta:.4f}));"
                    )
                    add_defcal("}")
                elif env == "CosineTapered":
                    amp = params.get("amp", 0.35)
                    rf = params.get("risefall_ns", 30.0)
                    gname = gname_raw or ("cx" if native_basis == "ibm_ecr" else "cz")
                    add_defcal(f"defcal {gname} {q_str} {{")
                    add_defcal(
                        f"    play({ch}_frame, cosine_tapered({amp:.6f}, {dur:.2f}ns, {rf:.2f}ns));"
                    )
                    if gname == "cx":
                        tgt = qubits[1] if len(qubits) > 1 else qubits[0]
                        add_defcal(f"    play(d{tgt}_frame, square(0.100000, {dur:.2f}ns));")
                    add_defcal("}")
                elif env == "Square":
                    amp = params.get("amp", 0.2)
                    gname = gname_raw or "reset"
                    add_defcal(f"defcal {gname} {q_str} {{")
                    add_defcal(f"    play({ch}_frame, square({amp:.6f}, {dur:.2f}ns));")
                    add_defcal("}")
                elif env == "Acquire":
                    add_defcal(f"defcal measure {q_str} -> bit {{")
                    add_defcal(f"    play({ch}_frame, square(0.250000, {dur:.2f}ns));")
                    add_defcal(f"    return capture_v0({ch}_frame, {dur:.2f}ns);")
                    add_defcal("}")
                else:
                    raise ValidationError(f"Unsupported pulse envelope {env!r}.")
                add_defcal("")

            if env == "FrameChange":
                add_time(
                    f"// t=[{start:.2f}ns, {end:.2f}ns] "
                    f"{ch}: FrameChange(phase={params.get('phase', 0.0):.6f})"
                )
            elif env == "GaussianDRAG":
                add_time(
                    f"// t=[{start:.2f}ns, {end:.2f}ns] "
                    f"{ch}: GaussianDRAG(amp={params.get('amp', 0.0):.4f}, "
                    f"sigma={params.get('sigma_ns', 0.0):.2f}ns, "
                    f"beta={params.get('beta', 0.0):.3f})"
                )
            elif env == "CosineTapered":
                add_time(
                    f"// t=[{start:.2f}ns, {end:.2f}ns] "
                    f"{ch}: CosineTapered(amp={params.get('amp', 0.0):.4f}, "
                    f"risefall={params.get('risefall_ns', 0.0):.2f}ns)"
                )
            elif env == "Square":
                add_time(
                    f"// t=[{start:.2f}ns, {end:.2f}ns] "
                    f"{ch}: Square(amp={params.get('amp', 0.0):.4f})"
                )
            elif env == "Acquire":
                add_time(f"// t=[{start:.2f}ns, {end:.2f}ns] {ch}: Acquire(dur={dur:.2f}ns)")
            else:
                raise ValidationError(f"Unsupported pulse envelope {env!r}.")

        add_header("}")
        add_header("")
        header.extend(defcal_lines)
        header.extend(timeline_lines)
        return "\n".join(header) + "\n"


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


def _su2_zyz_angles_4(
    u00: complex,
    u01: complex,
    u10: complex,
    u11: complex,
) -> tuple[float, float, float]:
    """Euler ZYZ decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam) in pure Python."""
    det = u00 * u11 - u01 * u10
    alpha = 0.5 * cmath.phase(det)
    pf = cmath.exp(-1.0j * alpha)
    v00 = u00 * pf
    v01 = u01 * pf
    v10 = u10 * pf
    v11 = u11 * pf
    theta = 2.0 * math.atan2(abs(v01), abs(v00))
    if theta < 1e-12:
        return math.remainder(2.0 * cmath.phase(v11), _TWO_PI), 0.0, 0.0
    if abs(math.pi - theta) < 1e-12:
        return math.remainder(2.0 * cmath.phase(v10), _TWO_PI), math.pi, 0.0
    sum_half = -cmath.phase(v00)
    diff_half = cmath.phase(v10)
    phi = math.remainder(sum_half + diff_half, _TWO_PI)
    lam = math.remainder(sum_half - diff_half, _TWO_PI)
    return phi, theta, lam


def _su2_zyz_angles(U: np.ndarray) -> tuple[float, float, float]:
    """Euler ZYZ decomposition U = exp(i alpha) RZ(phi) RY(theta) RZ(lam)."""
    u = np.asarray(U, dtype=np.complex128)
    return _su2_zyz_angles_4(
        complex(u[0, 0]),
        complex(u[0, 1]),
        complex(u[1, 0]),
        complex(u[1, 1]),
    )


_FIXED_1Q_MATRICES_4: dict[str, tuple[complex, complex, complex, complex]] = {
    "h": (_INV_SQRT2 + 0j, _INV_SQRT2 + 0j, _INV_SQRT2 + 0j, -_INV_SQRT2 + 0j),
    "x": (0j, 1.0 + 0j, 1.0 + 0j, 0j),
    "y": (0j, -1.0j, 1.0j, 0j),
    "z": (1.0 + 0j, 0j, 0j, -1.0 + 0j),
    "s": (1.0 + 0j, 0j, 0j, 1.0j),
    "sdg": (1.0 + 0j, 0j, 0j, -1.0j),
    "t": (1.0 + 0j, 0j, 0j, _INV_SQRT2 + 1.0j * _INV_SQRT2),
    "tdg": (1.0 + 0j, 0j, 0j, _INV_SQRT2 - 1.0j * _INV_SQRT2),
    "sx": (0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j),
    "sxdg": (0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j),
    "id": (1.0 + 0j, 0j, 0j, 1.0 + 0j),
    "_rx_p": (_INV_SQRT2 + 0j, -1.0j * _INV_SQRT2, -1.0j * _INV_SQRT2, _INV_SQRT2 + 0j),
    "_rx_m": (_INV_SQRT2 + 0j, 1.0j * _INV_SQRT2, 1.0j * _INV_SQRT2, _INV_SQRT2 + 0j),
}


def _op_1q_unitary_4(op: Operation) -> tuple[complex, complex, complex, complex]:
    name = op.name
    fixed = _FIXED_1Q_MATRICES_4.get(name)
    if fixed is not None:
        return fixed
    if name == "rx":
        half = 0.5 * _eval_param_float(op.params[0])
        c = math.cos(half)
        s = math.sin(half)
        return (c + 0j, -1.0j * s, -1.0j * s, c + 0j)
    if name == "ry":
        half = 0.5 * _eval_param_float(op.params[0])
        c = math.cos(half)
        s = math.sin(half)
        return (c + 0j, -s + 0j, s + 0j, c + 0j)
    if name == "rz":
        half = 0.5 * _eval_param_float(op.params[0])
        e_m = cmath.exp(-1.0j * half)
        e_p = cmath.exp(1.0j * half)
        return (e_m, 0j, 0j, e_p)
    if name == "p":
        phi = _eval_param_float(op.params[0])
        return (1.0 + 0j, 0j, 0j, cmath.exp(1.0j * phi))
    if name == "u":
        theta = _eval_param_float(op.params[0])
        phi = _eval_param_float(op.params[1])
        lam = _eval_param_float(op.params[2])
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return (
            c + 0j,
            -cmath.exp(1.0j * lam) * s,
            cmath.exp(1.0j * phi) * s,
            cmath.exp(1.0j * (phi + lam)) * c,
        )
    if name == "unitary" and op.matrix is not None:
        m = np.asarray(op.matrix, dtype=np.complex128)
        return (complex(m[0, 0]), complex(m[0, 1]), complex(m[1, 0]), complex(m[1, 1]))
    sub = Circuit(1).append(Operation(op.name, (0,), op.params, matrix=op.matrix))
    c0 = np.asarray(statevector(sub), dtype=np.complex128)
    c1 = np.asarray(statevector(Circuit(1).x(0).compose(sub)), dtype=np.complex128)
    return (complex(c0[0]), complex(c1[0]), complex(c0[1]), complex(c1[1]))


def _op_1q_unitary(op: Operation) -> np.ndarray:
    u00, u01, u10, u11 = _op_1q_unitary_4(op)
    return np.array([[u00, u01], [u10, u11]], dtype=np.complex128)


def _zyz_to_native_template(
    phi: float,
    theta: float,
    lam: float,
    basis: NativeBasis,
) -> tuple[tuple[str, tuple[float, ...]], ...]:
    seq: list[tuple[str, tuple[float, ...]]] = []
    if basis == "ibm_ecr":
        if abs(theta) < 1e-12:
            ang = math.remainder(phi + lam, _TWO_PI)
            if abs(ang) > 1e-12:
                seq.append(("rz", (ang,)))
            return tuple(seq)
        if abs(theta - math.pi) < 1e-12:
            if abs(lam) > 1e-12:
                seq.append(("rz", (lam,)))
            seq.append(("x", ()))
            ang_p = math.remainder(phi + math.pi, _TWO_PI)
            if abs(ang_p) > 1e-12:
                seq.append(("rz", (ang_p,)))
            return tuple(seq)
        if abs(lam) > 1e-12:
            seq.append(("rz", (lam,)))
        seq.append(("sx", ()))
        seq.append(("rz", (math.remainder(theta + math.pi, _TWO_PI),)))
        seq.append(("sx", ()))
        ang_f = math.remainder(phi + math.pi, _TWO_PI)
        if abs(ang_f) > 1e-12:
            seq.append(("rz", (ang_f,)))
        return tuple(seq)

    # cz_native: {rz, rx, ry, cz}
    if abs(theta) < 1e-12:
        ang = math.remainder(phi + lam, _TWO_PI)
        if abs(ang) > 1e-12:
            seq.append(("rz", (ang,)))
        return tuple(seq)
    if abs(lam) > 1e-12:
        seq.append(("rz", (lam,)))
    seq.append(("ry", (theta,)))
    if abs(phi) > 1e-12:
        seq.append(("rz", (phi,)))
    return tuple(seq)


_FIXED_NATIVE_TEMPLATES: dict[NativeBasis, dict[str, tuple[tuple[str, tuple[float, ...]], ...]]] = {
    basis: {
        gname: _zyz_to_native_template(*_su2_zyz_angles_4(*mat4), basis)
        for gname, mat4 in _FIXED_1Q_MATRICES_4.items()
    }
    for basis in ("ibm_ecr", "cz_native")
}


def _emit_1q_zyz(
    ops: list[Operation],
    q: int,
    phi: float,
    theta: float,
    lam: float,
    basis: NativeBasis,
) -> None:
    append = ops.append
    if basis == "ibm_ecr":
        if abs(theta) < 1e-12:
            ang = math.remainder(phi + lam, _TWO_PI)
            if abs(ang) > 1e-12:
                append(_fast_1p_op("rz", q, ang))
            return
        if abs(theta - math.pi) < 1e-12:
            if abs(lam) > 1e-12:
                append(_fast_1p_op("rz", q, lam))
            append(_cached_0p_op("x", (q,)))
            ang_p = math.remainder(phi + math.pi, _TWO_PI)
            if abs(ang_p) > 1e-12:
                append(_fast_1p_op("rz", q, ang_p))
            return
        if abs(lam) > 1e-12:
            append(_fast_1p_op("rz", q, lam))
        sx_op = _cached_0p_op("sx", (q,))
        append(sx_op)
        append(_fast_1p_op("rz", q, math.remainder(theta + math.pi, _TWO_PI)))
        append(sx_op)
        ang_f = math.remainder(phi + math.pi, _TWO_PI)
        if abs(ang_f) > 1e-12:
            append(_fast_1p_op("rz", q, ang_f))
        return

    # cz_native: {rz, rx, ry, cz}
    if abs(theta) < 1e-12:
        ang = math.remainder(phi + lam, _TWO_PI)
        if abs(ang) > 1e-12:
            append(_fast_1p_op("rz", q, ang))
        return
    if abs(lam) > 1e-12:
        append(_fast_1p_op("rz", q, lam))
    append(_fast_1p_op("ry", q, theta))
    if abs(phi) > 1e-12:
        append(_fast_1p_op("rz", q, phi))


def _cached_fixed_ops(basis: NativeBasis, gate_name: str, q: int) -> tuple[Operation, ...]:
    return get_compute_kernel().plan(
        "pulse-fixed-ops",
        (basis, gate_name, q),
        lambda: tuple(
            Operation(gname, (q,), params)
            for gname, params in _FIXED_NATIVE_TEMPLATES[basis][gate_name]
        ),
    )


def _cached_0p_op(gate_name: str, qubits: tuple[int, ...]) -> Operation:
    return get_compute_kernel().plan(
        "pulse-fixed-gate", (gate_name, qubits), lambda: Operation(gate_name, qubits)
    )


def _fast_1p_op(gate_name: str, q: int, angle: float) -> Operation:
    expr = _OBJ_NEW(Expression)
    _set = _OBJ_SETATTR
    _set(expr, "terms", ())
    _set(expr, "constant", angle)
    _set(expr, "op", None)
    _set(expr, "args", ())
    op = _OBJ_NEW(Operation)
    _set(op, "name", gate_name)
    _set(op, "qubits", (q,))
    _set(op, "params", (expr,))
    _set(op, "clbits", ())
    _set(op, "matrix", None)
    _set(op, "kraus", None)
    _set(op, "condition", None)
    _set(op, "blocks", ())
    return op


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

        adj = self.topology._adj_tuple
        sq_err = self.topology.single_qubit_errors
        t1_map = self.topology.t1_ns
        t2_map = self.topology.t2_ns
        tq_err = self.topology.two_qubit_errors

        # Rank physical qubits by coherence & 1Q error quality
        phys_score = [
            -float(sq_err[p]) + 1e-6 * min(float(t1_map[p]), float(t2_map[p])) + 1e-3 * len(adj[p])
            for p in range(n_phys)
        ]
        ranked_phys = sorted(range(n_phys), key=phys_score.__getitem__, reverse=True)

        # Interaction counts on logical qubits
        pair_weights: dict[tuple[int, int], int] = {}
        log_deg = [0] * n_log
        for op in circuit.operations:
            if len(op.qubits) == 2 and op.name != "barrier":
                a, b = op.qubits
                pair = (a, b) if a < b else (b, a)
                pair_weights[pair] = pair_weights.get(pair, 0) + 1
                log_deg[a] += 1
                log_deg[b] += 1

        candidates: list[dict[int, int]] = []
        # Candidate 0: greedy noise-aware connected placement
        if pair_weights and self.topology.coupling_edges:
            top_pair = max(pair_weights.items(), key=lambda kv: kv[1])[0]
            best_edge = min(
                self.topology.coupling_edges,
                key=lambda e: float(tq_err[e]) + float(sq_err[e[0]]) + float(sq_err[e[1]]),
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
            used_phys.update((p0, p1))

            remaining_log = sorted(
                (q for q in range(n_log) if q not in layout_greedy),
                key=log_deg.__getitem__,
                reverse=True,
            )
            for lq in remaining_log:
                mapped_nbrs = [
                    layout_greedy[other]
                    for other in range(n_log)
                    if other in layout_greedy
                    and ((lq, other) if lq < other else (other, lq)) in pair_weights
                ]
                best_p = -1
                best_val = -float("inf")
                for p in ranked_phys:
                    if p in used_phys:
                        continue
                    adj_p = adj[p]
                    adj_bonus = 0.0
                    for mp in mapped_nbrs:
                        if mp in adj_p:
                            edge_key = (p, mp) if p < mp else (mp, p)
                            adj_bonus += 1.0 - float(tq_err[edge_key])
                    val = 10.0 * adj_bonus + phys_score[p]
                    if val > best_val:
                        best_val = val
                        best_p = p
                assert best_p >= 0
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
        adj = self.topology._adj_tuple
        dist = self.topology._distance_matrix_list(0.5)
        err_pen_map = self.topology._edge_err_pen

        layout = dict(initial_layout)
        inv_layout = {p: logical for logical, p in layout.items()}
        ops = circuit.operations
        n_ops = len(ops)
        for op_chk in ops:
            if len(op_chk.qubits) == 2 and op_chk.name != "barrier":
                pu_c = layout[op_chk.qubits[0]]
                pv_c = layout[op_chk.qubits[1]]
                if not math.isfinite(dist[pu_c][pv_c]):
                    raise ValidationError(
                        f"HardwareTopology '{self.topology.name}' is disconnected "
                        f"between physical qubits {pu_c} and {pv_c}."
                    )

        routed_ops: list[Operation] = []
        append_routed = routed_ops.append
        decay = [1.0] * n_phys
        swap_count = 0
        idx = 0
        stagnant = 0
        max_stagnant = max(12, 4 * n_phys)

        while idx < n_ops:
            op = ops[idx]
            op_qubits = op.qubits
            if len(op_qubits) <= 1 or op.name == "barrier":
                mapped_q = tuple(layout[q] for q in op_qubits)
                if mapped_q == op_qubits:
                    append_routed(op)
                else:
                    new_op = _OBJ_NEW(Operation)
                    _set = _OBJ_SETATTR
                    _set(new_op, "name", op.name)
                    _set(new_op, "qubits", mapped_q)
                    _set(new_op, "params", op.params)
                    _set(new_op, "clbits", op.clbits)
                    _set(new_op, "matrix", op.matrix)
                    _set(new_op, "kraus", op.kraus)
                    _set(new_op, "condition", op.condition)
                    _set(new_op, "blocks", op.blocks)
                    append_routed(new_op)
                idx += 1
                continue

            u_log, v_log = op_qubits
            pu = layout[u_log]
            pv = layout[v_log]
            if pv in adj[pu]:
                if pu == u_log and pv == v_log:
                    append_routed(op)
                else:
                    new_op = _OBJ_NEW(Operation)
                    _set = _OBJ_SETATTR
                    _set(new_op, "name", op.name)
                    _set(new_op, "qubits", (pu, pv))
                    _set(new_op, "params", op.params)
                    _set(new_op, "clbits", op.clbits)
                    _set(new_op, "matrix", op.matrix)
                    _set(new_op, "kraus", op.kraus)
                    _set(new_op, "condition", op.condition)
                    _set(new_op, "blocks", op.blocks)
                    append_routed(new_op)
                idx += 1
                stagnant = 0
                if swap_count:
                    for k in range(n_phys):
                        decay[k] = 1.0
                continue

            if not math.isfinite(dist[pu][pv]):
                raise ValidationError(
                    f"HardwareTopology '{self.topology.name}' is disconnected between "
                    f"physical qubits {pu} and {pv}."
                )

            # Collect lookahead 2Q gates mapped to current physical qubits
            lookahead_phys: list[tuple[int, int]] = []
            end_look = min(n_ops, idx + 16)
            for j in range(idx + 1, end_look):
                op_j = ops[j]
                if len(op_j.qubits) == 2 and op_j.name != "barrier":
                    lookahead_phys.append((layout[op_j.qubits[0]], layout[op_j.qubits[1]]))

            # Release valve if heuristic stalls
            if stagnant >= max_stagnant:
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
                for k in range(n_phys):
                    decay[k] = 1.0
                stagnant = 0
            else:
                cand_edges: list[tuple[int, int]] = []
                seen_e: set[tuple[int, int]] = set()
                for p_end in (pu, pv):
                    for nbr in adj[p_end]:
                        e = (p_end, nbr) if p_end < nbr else (nbr, p_end)
                        if e not in seen_e:
                            seen_e.add(e)
                            cand_edges.append(e)

                best_edge = cand_edges[0]
                best_score = float("inf")
                n_look = len(lookahead_phys)
                inv_n_look = (0.5 / n_look) if n_look else 0.0
                for a, b in cand_edges:
                    new_pu = b if pu == a else (a if pu == b else pu)
                    new_pv = b if pv == a else (a if pv == b else pv)
                    d_now = dist[new_pu][new_pv]
                    d_look = 0.0
                    if n_look:
                        for p1, p2 in lookahead_phys:
                            p1_n = b if p1 == a else (a if p1 == b else p1)
                            p2_n = b if p2 == a else (a if p2 == b else p2)
                            d_look += dist[p1_n][p2_n]
                        d_look *= inv_n_look
                    err_pen = err_pen_map[(a, b)]
                    da = decay[a]
                    db = decay[b]
                    score = (da if da >= db else db) * (d_now + d_look + 0.5 * err_pen)
                    if score < best_score:
                        best_score = score
                        best_edge = (a, b)
                stagnant += 1

            pa, pb = best_edge
            append_routed(_cached_0p_op("swap", (pa, pb)))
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
        append_op = ops.append
        extend_ops = ops.extend
        basis = self.native_basis
        is_ibm_ecr = basis == "ibm_ecr"
        fixed_templates = _FIXED_NATIVE_TEMPLATES[basis]

        def emit_cx(c: int, t: int) -> None:
            if is_ibm_ecr:
                append_op(_cached_0p_op("cx", (c, t)))
            else:
                extend_ops(_cached_fixed_ops(basis, "h", t))
                append_op(_cached_0p_op("cz", (c, t)))
                extend_ops(_cached_fixed_ops(basis, "h", t))

        def emit_ry(q: int, angle: float) -> None:
            if abs(angle) < 1e-15:
                return
            if not is_ibm_ecr:
                append_op(_fast_1p_op("ry", q, angle))
            else:
                c_half = math.cos(0.5 * angle)
                s_half = math.sin(0.5 * angle)
                phi, theta, lam = _su2_zyz_angles_4(
                    c_half + 0j, -s_half + 0j, s_half + 0j, c_half + 0j
                )
                _emit_1q_zyz(ops, q, phi, theta, lam, basis)

        for op in routed.operations:
            name = op.name
            if (
                op.condition is not None
                or op.blocks
                or op.kraus is not None
                or name in _UNSUPPORTED_PULSE_OPS
            ):
                raise ValidationError(f"Unsupported operation {name!r} in pulse lowering.")
            if name in ("measure", "reset", "barrier"):
                append_op(op)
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
                if not is_ibm_ecr:
                    append_op(_cached_0p_op("cz", (c, t)))
                else:
                    extend_ops(_cached_fixed_ops(basis, "h", t))
                    append_op(_cached_0p_op("cx", (c, t)))
                    extend_ops(_cached_fixed_ops(basis, "h", t))
                continue
            if name == "cy":
                c, t = op.qubits
                append_op(_fast_1p_op("rz", t, -_HALF_PI))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, _HALF_PI))
                continue
            if name == "rzz":
                c, t = op.qubits
                theta = _eval_param_float(op.params[0])
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, theta))
                emit_cx(c, t)
                continue
            if name == "rxx":
                c, t = op.qubits
                theta = _eval_param_float(op.params[0])
                extend_ops(_cached_fixed_ops(basis, "h", c))
                extend_ops(_cached_fixed_ops(basis, "h", t))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, theta))
                emit_cx(c, t)
                extend_ops(_cached_fixed_ops(basis, "h", c))
                extend_ops(_cached_fixed_ops(basis, "h", t))
                continue
            if name == "ryy":
                c, t = op.qubits
                theta = _eval_param_float(op.params[0])
                extend_ops(_cached_fixed_ops(basis, "_rx_p", c))
                extend_ops(_cached_fixed_ops(basis, "_rx_p", t))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, theta))
                emit_cx(c, t)
                extend_ops(_cached_fixed_ops(basis, "_rx_m", c))
                extend_ops(_cached_fixed_ops(basis, "_rx_m", t))
                continue
            if name == "crz":
                c, t = op.qubits
                half = 0.5 * _eval_param_float(op.params[0])
                append_op(_fast_1p_op("rz", t, half))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, -half))
                emit_cx(c, t)
                continue
            if name == "cry":
                c, t = op.qubits
                half = 0.5 * _eval_param_float(op.params[0])
                emit_ry(t, half)
                emit_cx(c, t)
                emit_ry(t, -half)
                emit_cx(c, t)
                continue
            if name == "crx":
                c, t = op.qubits
                half = 0.5 * _eval_param_float(op.params[0])
                extend_ops(_cached_fixed_ops(basis, "h", t))
                append_op(_fast_1p_op("rz", t, half))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, -half))
                emit_cx(c, t)
                extend_ops(_cached_fixed_ops(basis, "h", t))
                continue
            if name == "cp":
                c, t = op.qubits
                half = 0.5 * _eval_param_float(op.params[0])
                append_op(_fast_1p_op("rz", c, half))
                append_op(_fast_1p_op("rz", t, half))
                emit_cx(c, t)
                append_op(_fast_1p_op("rz", t, -half))
                emit_cx(c, t)
                continue
            if name == "ch":
                c, t = op.qubits
                emit_ry(t, 0.25 * math.pi)
                emit_cx(c, t)
                emit_ry(t, -0.25 * math.pi)
                continue
            if len(op.qubits) == 1:
                if not is_ibm_ecr and name in ("rx", "ry"):
                    theta = math.remainder(_eval_param_float(op.params[0]), _TWO_PI)
                    if abs(theta) >= 1e-12:
                        append_op(_fast_1p_op(name, op.qubits[0], theta))
                elif (is_ibm_ecr and name in ("rz", "sx", "x")) or (
                    not is_ibm_ecr and name == "rz"
                ):
                    append_op(op)
                else:
                    if name in fixed_templates:
                        extend_ops(_cached_fixed_ops(basis, name, op.qubits[0]))
                    else:
                        u00, u01, u10, u11 = _op_1q_unitary_4(op)
                        phi, theta, lam = _su2_zyz_angles_4(u00, u01, u10, u11)
                        _emit_1q_zyz(ops, op.qubits[0], phi, theta, lam, basis)
                continue
            raise ValidationError(f"Unsupported gate {name!r} in pulse lowering.")

        return Circuit(
            routed.num_qubits,
            operations=tuple(ops),
            num_clbits=routed.num_clbits,
            global_phase=routed.global_phase,
        )

    def _schedule_pulses(
        self,
        native_circuit: Circuit,
        *,
        scheduling_mode: SchedulingMode = "asap",
    ) -> PulseSchedule:
        if scheduling_mode not in _SUPPORTED_SCHEDULING_MODES:
            raise ValidationError(
                f"scheduling_mode must be one of {sorted(_SUPPORTED_SCHEDULING_MODES)}; "
                f"got {scheduling_mode!r}."
            )
        n_phys = self.topology.num_qubits
        qubit_ready = [0.0] * n_phys
        dur_1q = self.topology.single_qubit_duration_ns
        dur_2q = self.topology.two_qubit_duration_ns
        sigma_1q = dur_1q * 0.25
        rf_2q = min(0.15 * dur_2q, 30.0)
        meas_dur = dur_2q if dur_2q >= 300.0 else 300.0
        d_channels = tuple(f"d{q}" for q in range(n_phys))
        m_channels = tuple(f"m{q}" for q in range(n_phys))
        u_channels: dict[tuple[int, int], str] = {}

        if scheduling_mode == "asap":
            insts: list[PulseInstruction] = []
            add_inst = insts.append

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
                    theta = _eval_param_float(op.params[0])
                    add_inst(
                        _make_instruction(
                            d_channels[q],
                            qubit_ready[q],
                            0.0,
                            "FrameChange",
                            {"phase": -theta},
                            (q,),
                            "rz",
                        )
                    )
                    continue
                if name == "sx" or name == "x":
                    q = op.qubits[0]
                    t0 = qubit_ready[q]
                    amp = 0.25 if name == "sx" else 0.50
                    add_inst(
                        _make_instruction(
                            d_channels[q],
                            t0,
                            dur_1q,
                            "GaussianDRAG",
                            {"amp": amp, "sigma_ns": sigma_1q, "beta": 0.5},
                            (q,),
                            name,
                        )
                    )
                    qubit_ready[q] = t0 + dur_1q
                    continue
                if name == "rx" or name == "ry":
                    q = op.qubits[0]
                    theta = math.remainder(_eval_param_float(op.params[0]), _TWO_PI)
                    if abs(theta) < 1e-12:
                        continue
                    t0 = qubit_ready[q]
                    amp = 0.5 * (theta / math.pi)
                    phase = 0.0 if name == "rx" else _HALF_PI
                    add_inst(
                        _make_instruction(
                            d_channels[q],
                            t0,
                            dur_1q,
                            "GaussianDRAG",
                            {"amp": amp, "sigma_ns": sigma_1q, "beta": 0.5, "phase": phase},
                            (q,),
                            name,
                        )
                    )
                    qubit_ready[q] = t0 + dur_1q
                    continue
                if name == "cx" or name == "cz":
                    q0, q1 = op.qubits
                    r0 = qubit_ready[q0]
                    r1 = qubit_ready[q1]
                    t0 = r0 if r0 >= r1 else r1
                    u_key = (q0, q1)
                    u_ch = u_channels.get(u_key)
                    if u_ch is None:
                        u_ch = f"u{q0}_{q1}"
                        u_channels[u_key] = u_ch
                    add_inst(
                        _make_instruction(
                            u_ch,
                            t0,
                            dur_2q,
                            "CosineTapered",
                            {"amp": 0.35, "risefall_ns": rf_2q},
                            u_key,
                            name,
                        )
                    )
                    if name == "cx":
                        add_inst(
                            _make_instruction(
                                d_channels[q1],
                                t0,
                                dur_2q,
                                "Square",
                                {"amp": 0.10},
                                (q1,),
                                "ecr_rotary",
                            )
                        )
                    t_end = t0 + dur_2q
                    qubit_ready[q0] = t_end
                    qubit_ready[q1] = t_end
                    continue
                if name == "reset":
                    q = op.qubits[0]
                    t0 = qubit_ready[q]
                    add_inst(
                        _make_instruction(
                            d_channels[q],
                            t0,
                            dur_2q,
                            "Square",
                            {"amp": 0.20},
                            (q,),
                            "reset",
                        )
                    )
                    qubit_ready[q] = t0 + dur_2q
                    continue
                if name == "measure":
                    q = op.qubits[0]
                    t0 = qubit_ready[q]
                    add_inst(
                        _make_instruction(
                            m_channels[q],
                            t0,
                            meas_dur,
                            "Acquire",
                            {"amp": 0.25},
                            (q,),
                            "measure",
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

        # O(G) ALAP scheduling: forward pass computes makespan + parsed specs, backward pass places
        specs: list[tuple[str, tuple[int, ...], float, float]] = []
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
                specs.append(("barrier", qs, 0.0, 0.0))
                continue
            if name == "rz":
                q = op.qubits[0]
                theta = _eval_param_float(op.params[0])
                specs.append(("rz", (q,), 0.0, -theta))
                continue
            if name == "sx" or name == "x":
                q = op.qubits[0]
                qubit_ready[q] += dur_1q
                specs.append((name, (q,), dur_1q, 0.25 if name == "sx" else 0.50))
                continue
            if name == "rx" or name == "ry":
                q = op.qubits[0]
                theta = math.remainder(_eval_param_float(op.params[0]), _TWO_PI)
                if abs(theta) < 1e-12:
                    continue
                qubit_ready[q] += dur_1q
                specs.append((name, (q,), dur_1q, 0.5 * (theta / math.pi)))
                continue
            if name == "cx" or name == "cz":
                q0, q1 = op.qubits
                r0 = qubit_ready[q0]
                r1 = qubit_ready[q1]
                t_end = (r0 if r0 >= r1 else r1) + dur_2q
                qubit_ready[q0] = t_end
                qubit_ready[q1] = t_end
                specs.append((name, (q0, q1), dur_2q, 0.35))
                continue
            if name == "reset":
                q = op.qubits[0]
                qubit_ready[q] += dur_2q
                specs.append(("reset", (q,), dur_2q, 0.20))
                continue
            if name == "measure":
                q = op.qubits[0]
                qubit_ready[q] += meas_dur
                specs.append(("measure", (q,), meas_dur, 0.25))
                continue
            raise ValidationError(f"Unsupported native operation {name!r} in pulse scheduling.")

        makespan = max(qubit_ready) if qubit_ready else 0.0
        qubit_latest = [makespan] * n_phys
        rev_insts: list[PulseInstruction] = []
        add_rev = rev_insts.append

        for name, qs, dur, val in reversed(specs):
            if name == "barrier":
                t_sync = min(qubit_latest[q] for q in qs)
                for q in qs:
                    qubit_latest[q] = t_sync
                continue
            if name == "rz":
                q = qs[0]
                add_rev(
                    _make_instruction(
                        d_channels[q],
                        qubit_latest[q],
                        0.0,
                        "FrameChange",
                        {"phase": val},
                        qs,
                        "rz",
                    )
                )
                continue
            if name == "sx" or name == "x":
                q = qs[0]
                t0 = max(0.0, qubit_latest[q] - dur)
                add_rev(
                    _make_instruction(
                        d_channels[q],
                        t0,
                        dur,
                        "GaussianDRAG",
                        {"amp": val, "sigma_ns": sigma_1q, "beta": 0.5},
                        qs,
                        name,
                    )
                )
                qubit_latest[q] = t0
                continue
            if name == "rx" or name == "ry":
                q = qs[0]
                t0 = max(0.0, qubit_latest[q] - dur)
                phase = 0.0 if name == "rx" else _HALF_PI
                add_rev(
                    _make_instruction(
                        d_channels[q],
                        t0,
                        dur,
                        "GaussianDRAG",
                        {"amp": val, "sigma_ns": sigma_1q, "beta": 0.5, "phase": phase},
                        qs,
                        name,
                    )
                )
                qubit_latest[q] = t0
                continue
            if name == "cx" or name == "cz":
                q0, q1 = qs
                l0 = qubit_latest[q0]
                l1 = qubit_latest[q1]
                t_end = l0 if l0 <= l1 else l1
                t0 = max(0.0, t_end - dur)
                u_key = (q0, q1)
                u_ch = u_channels.get(u_key)
                if u_ch is None:
                    u_ch = f"u{q0}_{q1}"
                    u_channels[u_key] = u_ch
                if name == "cx":
                    add_rev(
                        _make_instruction(
                            d_channels[q1],
                            t0,
                            dur,
                            "Square",
                            {"amp": 0.10},
                            (q1,),
                            "ecr_rotary",
                        )
                    )
                add_rev(
                    _make_instruction(
                        u_ch,
                        t0,
                        dur,
                        "CosineTapered",
                        {"amp": 0.35, "risefall_ns": rf_2q},
                        u_key,
                        name,
                    )
                )
                qubit_latest[q0] = t0
                qubit_latest[q1] = t0
                continue
            if name == "reset":
                q = qs[0]
                t0 = max(0.0, qubit_latest[q] - dur)
                add_rev(
                    _make_instruction(
                        d_channels[q],
                        t0,
                        dur,
                        "Square",
                        {"amp": val},
                        qs,
                        "reset",
                    )
                )
                qubit_latest[q] = t0
                continue
            if name == "measure":
                q = qs[0]
                t0 = max(0.0, qubit_latest[q] - dur)
                add_rev(
                    _make_instruction(
                        m_channels[q],
                        t0,
                        dur,
                        "Acquire",
                        {"amp": val},
                        qs,
                        "measure",
                    )
                )
                qubit_latest[q] = t0
                continue

        rev_insts.reverse()
        return PulseSchedule(
            instructions=tuple(rev_insts),
            num_qubits=n_phys,
            native_basis=self.native_basis,
        )

    def _estimate_fidelity(
        self,
        native_circuit: Circuit,
        schedule: PulseSchedule,
    ) -> tuple[float, float, float]:
        n_phys = self.topology.num_qubits
        sq_err = self.topology.single_qubit_errors
        tq_err = self.topology.two_qubit_errors
        dur_1q = self.topology.single_qubit_duration_ns
        dur_2q = self.topology.two_qubit_duration_ns
        t1_map = self.topology.t1_ns
        t2_map = self.topology.t2_ns

        gate_fid = 1.0
        active_qubits: set[int] = set()
        busy_ns = [0.0] * n_phys
        skip_ops = {"rz", "barrier", "id", "measure", "reset"}

        for op in native_circuit.operations:
            qs = op.qubits
            for q in qs:
                active_qubits.add(q)
            if op.name in skip_ops:
                continue
            n_q = len(qs)
            if n_q == 1:
                q = qs[0]
                e1 = 1.0 - float(sq_err[q])
                gate_fid *= e1 if e1 > 0.0 else 0.0
                busy_ns[q] += dur_1q
            elif n_q == 2:
                u, v = qs
                pair = (u, v) if u < v else (v, u)
                if pair not in tq_err:
                    raise ValidationError(f"Edge ({u}, {v}) is not in coupling_edges.")
                e2 = 1.0 - float(tq_err[pair])
                gate_fid *= e2 if e2 > 0.0 else 0.0
                busy_ns[u] += dur_2q
                busy_ns[v] += dur_2q
            else:
                raise ValidationError(
                    f"Unsupported operation arity ({n_q} qubits) for "
                    f"{op.name!r} in fidelity estimation."
                )

        makespan = schedule.total_duration_ns
        decoh = 1.0
        for q in active_qubits:
            t1 = float(t1_map[q])
            t2 = float(t2_map[q])
            idle = makespan - busy_ns[q]
            if idle < 0.0:
                idle = 0.0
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
        scheduling_mode: SchedulingMode = "asap",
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
            raw_candidates = self._candidate_layouts(circuit)
            candidates = []
            seen_layouts: set[tuple[tuple[int, int], ...]] = set()
            for cand in raw_candidates:
                sig = tuple(sorted(cand.items()))
                if sig not in seen_layouts:
                    seen_layouts.add(sig)
                    candidates.append(cand)

        best_report: PulseCompilationReport | None = None
        last_error: ValidationError | None = None
        for cand in candidates:
            try:
                routed, final_layout, swap_count = self._route_with_layout(circuit, cand)
            except ValidationError as exc:
                last_error = exc
                continue
            native_circ = self._lower_to_native(routed)
            schedule = self._schedule_pulses(native_circ, scheduling_mode=scheduling_mode)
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
    "clear_waveform_cache",
    "synthesize_instruction_waveform",
    "waveform_cache_info",
]
