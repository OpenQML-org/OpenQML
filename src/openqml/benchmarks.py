"""Unified Simulator & Cross-Framework Benchmark Harness (`run_simulator_benchmark`).

Measures real wall-time (median, min, p95, IQR), gate-fusion compression ratio,
C/OpenMP/SIMD vs pure-NumPy speedup, and cross-engine numerical agreement across
all 6 OpenQML simulator engines without eager heavy imports.
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ._random import resolve_seed

EngineStatus = Literal["ok", "skipped", "error"]
CircuitFamily = Literal[
    "random_hea",
    "clifford",
    "near_clifford_t",
    "local_mps_1d",
    "pauli_heisenberg",
    "noisy_depolarizing",
]


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    n_qubits: int
    depth: int
    circuit_family: CircuitFamily
    circuit_factory: Callable[[int, int, int], Any]
    observable_factory: Callable[[int], Any]
    engines: tuple[str, ...]
    reference_engine: str = "statevector_c"
    atol_overrides: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkResult:
    case_name: str
    circuit_family: CircuitFamily
    engine: str
    n_qubits: int
    depth: int
    status: EngineStatus
    wall_time_ms: float | None = None
    min_time_ms: float | None = None
    p95_time_ms: float | None = None
    iqr_ms: float | None = None
    raw_gate_count: int | None = None
    fused_gate_count: int | None = None
    fusion_compression_ratio: float | None = None
    speedup_vs_numpy: float | None = None
    expectation_value: float | None = None
    max_abs_error: float | None = None
    error_bound: float | None = None
    agreement_passed: bool | None = None
    peak_memory_mb: float | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        def _clean(v: Any) -> Any:
            if isinstance(v, (np.floating, float)):
                fv = float(v)
                return fv if math.isfinite(fv) else None
            if isinstance(v, (np.integer, int)):
                return int(v)
            if isinstance(v, (np.bool_, bool)):
                return bool(v)
            return v

        return {
            "case_name": self.case_name,
            "circuit_family": self.circuit_family,
            "engine": self.engine,
            "n_qubits": int(self.n_qubits),
            "depth": int(self.depth),
            "status": self.status,
            "wall_time_ms": _clean(self.wall_time_ms),
            "min_time_ms": _clean(self.min_time_ms),
            "p95_time_ms": _clean(self.p95_time_ms),
            "iqr_ms": _clean(self.iqr_ms),
            "raw_gate_count": _clean(self.raw_gate_count),
            "fused_gate_count": _clean(self.fused_gate_count),
            "fusion_compression_ratio": _clean(self.fusion_compression_ratio),
            "speedup_vs_numpy": _clean(self.speedup_vs_numpy),
            "expectation_value": _clean(self.expectation_value),
            "max_abs_error": _clean(self.max_abs_error),
            "error_bound": _clean(self.error_bound),
            "agreement_passed": _clean(self.agreement_passed),
            "peak_memory_mb": _clean(self.peak_memory_mb),
            "note": self.note,
        }


@dataclass(frozen=True)
class BenchmarkSuite:
    results: tuple[BenchmarkResult, ...]
    environment: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        ok_res = [r for r in self.results if r.status == "ok"]
        speedups = [r.speedup_vs_numpy for r in ok_res if r.speedup_vs_numpy is not None]
        agreements = [r.agreement_passed for r in ok_res if r.agreement_passed is not None]
        return {
            "total": len(self.results),
            "ok": len(ok_res),
            "skipped": sum(1 for r in self.results if r.status == "skipped"),
            "error": sum(1 for r in self.results if r.status == "error"),
            "max_c_speedup": max(speedups, default=None),
            "all_agreements_passed": all(agreements) if agreements else True,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment": dict(self.environment),
            "summary": self.summary(),
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, include_skipped: bool = False) -> str:
        rows = [r for r in self.results if include_skipped or r.status != "skipped"]
        lines = [
            "### OpenQML Simulator Benchmark",
            "",
            (
                "| Case | Qubits | Engine | Status | Median (ms) | Fusion Ratio | C "
                "Speedup | ExpVal | AbsErr | Pass |"
            ),
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for r in rows:
            wt = f"{r.wall_time_ms:.2f}" if r.wall_time_ms is not None else "—"
            fr = (
                f"{r.fusion_compression_ratio:.2f}x"
                if r.fusion_compression_ratio is not None
                else "—"
            )
            sp = f"{r.speedup_vs_numpy:.2f}x" if r.speedup_vs_numpy is not None else "—"
            ev = f"{r.expectation_value:.6f}" if r.expectation_value is not None else "—"
            ae = f"{r.max_abs_error:.2e}" if r.max_abs_error is not None else "—"
            ok = (
                "PASS"
                if r.agreement_passed is True
                else ("FAIL" if r.agreement_passed is False else "—")
            )
            lines.append(
                f"| {r.case_name} | {r.n_qubits} | {r.engine} | {r.status} | {wt} | "
                f"{fr} | {sp} | {ev} | {ae} | {ok} |"
            )
        return "\n".join(lines)


def _hea_circuit(n: int, depth: int, seed: int):
    from .ir.core import Circuit

    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for _ in range(depth):
        for q in range(n):
            c = c.ry(float(rng.uniform(-math.pi, math.pi)), q).rz(
                float(rng.uniform(-math.pi, math.pi)), q
            )
        for q in range(0, n - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            c = c.cz(q, q + 1)
    return c


def _clifford_circuit(n: int, depth: int, seed: int):
    from .ir.core import Circuit

    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for q in range(n):
        c = c.h(q)
    for _ in range(depth):
        for q in range(n):
            if rng.random() < 0.5:
                c = c.s(q)
            else:
                c = c.h(q)
        for q in range(0, n - 1, 2):
            c = c.cx(q, q + 1)
    return c


def _near_clifford_circuit(n: int, depth: int, seed: int):
    c = _clifford_circuit(n, max(1, depth - 1), seed)
    t_count = min(4, n)
    for q in range(t_count):
        c = c.t(q)
    return c


def _z0_obs(n: int):
    from .ir.observables import PauliString

    return PauliString("Z" + "I" * (n - 1))


def _time_call(
    fn: Callable[[], Any], n_warmup: int, n_repeats: int
) -> tuple[Any, list[float], float]:
    for _ in range(n_warmup):
        fn()
    times: list[float] = []
    out = None
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        for _ in range(n_repeats):
            was_gc = gc.isenabled()
            gc.disable()
            t0 = time.perf_counter_ns()
            try:
                out = fn()
            finally:
                t1 = time.perf_counter_ns()
                if was_gc:
                    gc.enable()
            times.append((t1 - t0) / 1e6)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return out, times, peak_bytes / (1024.0 * 1024.0)


def run_simulator_benchmark(
    qubit_counts: Sequence[int] = (8, 10, 12),
    *,
    depth: int = 4,
    engines: Sequence[str] | None = None,
    cases: Sequence[BenchmarkCase] | None = None,
    n_warmup: int = 1,
    n_repeats: int = 3,
    n_trajectories: int = 256,
    mps_max_bond_dim: int = 32,
    pauli_truncation: float = 1e-4,
    include_noisy: bool = True,
    max_memory_mb: float = 2048.0,
    seed: int | None = None,
) -> BenchmarkSuite:
    """Run unified timing, fusion, C/NumPy speedup, and cross-engine agreement benchmarks."""
    seed = resolve_seed(seed)
    from . import __version__
    from .errors import ValidationError
    from .runtime.backends import ExecutionOptions
    from .runtime.environment import hardware_summary

    try:
        from .sim import _cpu_kernels
    except ImportError:
        _cpu_kernels = None
    import openqml.sim.dense as dense_mod

    from .sim._extended_stabilizer import ExtendedStabilizerPlan
    from .sim._fusion import fuse_circuit_gates
    from .sim._mps import MPSBackend
    from .sim._stabilizer import readouts
    from .sim.dense import expectation
    from .sim.pauli_prop import PauliPropagationPlan
    from .sim.trajectories import (
        ChannelKind,
        ChannelSpec,
        NoiseModel,
        QuantumTrajectoryPlan,
        TrajectoryConfig,
    )

    if isinstance(qubit_counts, (str, bytes)):
        raise ValidationError(
            "qubit_counts must be a sequence of positive integers, not a string.",
            hint="Pass a tuple or list of integers, e.g. qubit_counts=(6, 8).",
        )
    try:
        raw_qubits = tuple(qubit_counts)
    except TypeError as exc:
        raise ValidationError(
            "qubit_counts must be a non-empty sequence of positive integers.",
            hint="Pass a tuple or list of integers, e.g. qubit_counts=(6, 8).",
        ) from exc
    if not raw_qubits or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 1
        for n in raw_qubits
    ):
        raise ValidationError("qubit_counts must be a non-empty sequence of positive integers.")
    qubit_list = tuple(int(n) for n in raw_qubits)
    if engines is not None:
        if isinstance(engines, (str, bytes)):
            raise ValidationError(
                "engines must be a sequence of engine names, not a string.",
                hint=(
                    "Pass a tuple or list of engine names, e.g. engines=('statevector_c', "
                    "'statevector_numpy')."
                ),
            )
        try:
            engines = tuple(engines)
        except TypeError as exc:
            raise ValidationError("engines must be a sequence of engine names.") from exc
    if (
        isinstance(depth, (bool, np.bool_))
        or not isinstance(depth, (int, np.integer))
        or int(depth) < 1
    ):
        raise ValidationError("depth must be a positive integer.")
    depth = int(depth)
    if (
        isinstance(n_warmup, (bool, np.bool_))
        or not isinstance(n_warmup, (int, np.integer))
        or int(n_warmup) < 0
    ):
        raise ValidationError("n_warmup must be a non-negative integer.")
    n_warmup = int(n_warmup)
    if (
        isinstance(n_repeats, (bool, np.bool_))
        or not isinstance(n_repeats, (int, np.integer))
        or int(n_repeats) < 1
    ):
        raise ValidationError("n_repeats must be a positive integer.")
    n_repeats = int(n_repeats)
    if (
        isinstance(n_trajectories, (bool, np.bool_))
        or not isinstance(n_trajectories, (int, np.integer))
        or int(n_trajectories) < 1
    ):
        raise ValidationError("n_trajectories must be a positive integer.")
    n_trajectories = int(n_trajectories)
    if (
        isinstance(mps_max_bond_dim, (bool, np.bool_))
        or not isinstance(mps_max_bond_dim, (int, np.integer))
        or int(mps_max_bond_dim) < 1
    ):
        raise ValidationError("mps_max_bond_dim must be a positive integer.")
    mps_max_bond_dim = int(mps_max_bond_dim)
    if (
        isinstance(pauli_truncation, (bool, np.bool_))
        or not isinstance(pauli_truncation, (int, float, np.integer, np.floating))
        or not math.isfinite(float(pauli_truncation))
        or float(pauli_truncation) < 0
    ):
        raise ValidationError("pauli_truncation must be a finite non-negative number.")
    pauli_truncation = float(pauli_truncation)
    if (
        isinstance(max_memory_mb, (bool, np.bool_))
        or not isinstance(max_memory_mb, (int, float, np.integer, np.floating))
        or not math.isfinite(float(max_memory_mb))
        or float(max_memory_mb) <= 0
    ):
        raise ValidationError("max_memory_mb must be a finite positive number.")
    max_memory_mb = float(max_memory_mb)
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or int(seed) < 0
    ):
        raise ValidationError("seed must be a non-negative integer.")
    seed = int(seed)
    if type(include_noisy) is not bool:
        raise ValidationError("include_noisy must be a boolean.")
    if cases is not None:
        if isinstance(cases, (str, bytes)):
            raise ValidationError(
                "cases must be a sequence of BenchmarkCase objects, not a string."
            )
        try:
            cases = tuple(cases)
        except TypeError as exc:
            raise ValidationError("cases must be a sequence of BenchmarkCase objects.") from exc
        if any(not isinstance(c, BenchmarkCase) for c in cases):
            raise ValidationError("cases must contain only BenchmarkCase objects.")

    c_active = _cpu_kernels is not None
    hw = hardware_summary()
    env_info = {
        "openqml_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count() or 1,
        "c_kernel_active": c_active,
        "recommended_backend": hw["recommended_backend"],
        "resolved_default_engine": hw["resolved_default_engine"],
        "platform": platform.platform(),
    }

    if cases is None:
        built: list[BenchmarkCase] = []
        for n in qubit_list:
            built.append(
                BenchmarkCase(
                    name=f"hea_{n}q",
                    n_qubits=n,
                    depth=depth,
                    circuit_family="random_hea",
                    circuit_factory=_hea_circuit,
                    observable_factory=_z0_obs,
                    engines=tuple(engines)
                    if engines is not None
                    else ("statevector_c", "statevector_numpy", "mps"),
                )
            )
            built.append(
                BenchmarkCase(
                    name=f"clifford_{n}q",
                    n_qubits=n,
                    depth=depth,
                    circuit_family="clifford",
                    circuit_factory=_clifford_circuit,
                    observable_factory=_z0_obs,
                    engines=tuple(engines)
                    if engines is not None
                    else (
                        "statevector_c",
                        "statevector_numpy",
                        "clifford_tableau",
                        "pauli_propagation",
                    ),
                )
            )
            built.append(
                BenchmarkCase(
                    name=f"near_clifford_{n}q",
                    n_qubits=n,
                    depth=depth,
                    circuit_family="near_clifford_t",
                    circuit_factory=_near_clifford_circuit,
                    observable_factory=_z0_obs,
                    engines=tuple(engines)
                    if engines is not None
                    else ("statevector_c", "statevector_numpy", "extended_stabilizer"),
                )
            )
            if include_noisy and n <= 12 and (engines is None or "quantum_trajectory" in engines):
                built.append(
                    BenchmarkCase(
                        name=f"noisy_{n}q",
                        n_qubits=n,
                        depth=2,
                        circuit_family="noisy_depolarizing",
                        circuit_factory=lambda nq, d, s: _hea_circuit(nq, d, s),
                        observable_factory=_z0_obs,
                        engines=("quantum_trajectory",),
                        reference_engine="quantum_trajectory",
                    )
                )
        cases = built

    results: list[BenchmarkResult] = []
    for idx, case in enumerate(cases):
        circ = case.circuit_factory(case.n_qubits, case.depth, seed + idx)
        obs = case.observable_factory(case.n_qubits)
        raw_gates = len(circ.operations)
        fused_blocks = fuse_circuit_gates(
            circ.operations, case.n_qubits, max_qubits=3, fold_constants=True
        )
        fused_gates = len(fused_blocks)
        fusion_ratio = raw_gates / max(1, fused_gates)

        ref_val: float | None = None
        np_time: float | None = None
        case_results: list[BenchmarkResult] = []

        for eng in case.engines:
            if eng == "statevector_c" and not c_active:
                case_results.append(
                    BenchmarkResult(
                        case_name=case.name,
                        circuit_family=case.circuit_family,
                        engine=eng,
                        n_qubits=case.n_qubits,
                        depth=case.depth,
                        status="skipped",
                        note="C/OpenMP extension not built",
                    )
                )
                continue
            sv_mb = 16.0 * (1 << case.n_qubits) / (1024.0 * 1024.0)
            if eng in {"statevector_c", "statevector_numpy"} and sv_mb > max_memory_mb:
                case_results.append(
                    BenchmarkResult(
                        case_name=case.name,
                        circuit_family=case.circuit_family,
                        engine=eng,
                        n_qubits=case.n_qubits,
                        depth=case.depth,
                        status="skipped",
                        note="exceeds max_memory_mb",
                    )
                )
                continue

            try:
                err_bound = 0.0
                if eng == "statevector_c":

                    def _run(circ=circ, obs=obs):
                        return float(np.real(expectation(circ, obs)))
                elif eng == "statevector_numpy":

                    def _run(circ=circ, obs=obs):
                        saved = dense_mod._cpu_kernels
                        dense_mod._cpu_kernels = None
                        try:
                            return float(np.real(expectation(circ, obs)))
                        finally:
                            dense_mod._cpu_kernels = saved
                elif eng == "clifford_tableau":

                    def _run(circ=circ, obs=obs):
                        return float(readouts(circ, (obs,))[0])
                elif eng == "extended_stabilizer":
                    plan = ExtendedStabilizerPlan.compile(circ, (obs,), max_non_clifford=8)

                    def _run(plan=plan):
                        return float(plan.expectations()[0])
                elif eng == "mps":
                    mps = MPSBackend(max_bond_dimension=mps_max_bond_dim)
                    opts = ExecutionOptions(max_memory_mb=max_memory_mb)

                    def _run(circ=circ, obs=obs, mps=mps, opts=opts):
                        res = mps.readout(circ, (obs,), options=opts)
                        return float(res.values[0]), float(res.absolute_error_bounds[0])
                elif eng == "pauli_propagation":
                    pp = PauliPropagationPlan(
                        circ, obs, tau=pauli_truncation, w_max=min(case.n_qubits, 8)
                    )

                    def _run(pp=pp):
                        rep = pp.run()
                        return float(rep.expectation), float(rep.eps_trunc_op)
                elif eng == "quantum_trajectory":
                    nm = NoiseModel(
                        default_1q=(ChannelSpec(ChannelKind.DEPOLARIZING_1Q, p=0.01),),
                        default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.02),),
                    )
                    qtp = QuantumTrajectoryPlan(
                        circ,
                        nm,
                        TrajectoryConfig(
                            n_trajectories=n_trajectories,
                            seed=seed + idx,
                            max_memory_mb=max_memory_mb,
                        ),
                    )

                    def _run(qtp=qtp, obs=obs):
                        rep = qtp.run((obs,))
                        return float(rep.expectations[0]), float(rep.empirical_bernstein_ci[0])
                else:
                    case_results.append(
                        BenchmarkResult(
                            case_name=case.name,
                            circuit_family=case.circuit_family,
                            engine=eng,
                            n_qubits=case.n_qubits,
                            depth=case.depth,
                            status="skipped",
                            note=f"Unknown engine {eng!r}",
                        )
                    )
                    continue

                raw_out, times, peak_mb = _time_call(_run, n_warmup, n_repeats)
                if isinstance(raw_out, tuple):
                    val, err_bound = raw_out
                else:
                    val = float(raw_out)

                med_ms = float(np.median(times))
                min_ms = float(np.min(times))
                p95_ms = float(np.percentile(times, 95))
                iqr_ms = float(np.percentile(times, 75) - np.percentile(times, 25))
                if eng == "statevector_numpy":
                    np_time = med_ms
                if eng == case.reference_engine:
                    ref_val = val

                case_results.append(
                    BenchmarkResult(
                        case_name=case.name,
                        circuit_family=case.circuit_family,
                        engine=eng,
                        n_qubits=case.n_qubits,
                        depth=case.depth,
                        status="ok",
                        wall_time_ms=med_ms,
                        min_time_ms=min_ms,
                        p95_time_ms=p95_ms,
                        iqr_ms=iqr_ms,
                        raw_gate_count=raw_gates,
                        fused_gate_count=fused_gates if eng == "statevector_c" else None,
                        fusion_compression_ratio=fusion_ratio if eng == "statevector_c" else None,
                        expectation_value=val,
                        error_bound=err_bound,
                        peak_memory_mb=peak_mb,
                    )
                )
            except Exception as exc:
                case_results.append(
                    BenchmarkResult(
                        case_name=case.name,
                        circuit_family=case.circuit_family,
                        engine=eng,
                        n_qubits=case.n_qubits,
                        depth=case.depth,
                        status="error",
                        note=f"{type(exc).__name__}: {exc}",
                    )
                )

        # Fall back to statevector_numpy (or first ok engine) if reference_engine was
        # skipped/omitted
        if ref_val is None:
            for r in case_results:
                if (
                    r.status == "ok"
                    and r.engine == "statevector_numpy"
                    and r.expectation_value is not None
                ):
                    ref_val = r.expectation_value
                    break
        if ref_val is None:
            for r in case_results:
                if r.status == "ok" and r.expectation_value is not None:
                    ref_val = r.expectation_value
                    break
        # Backfill reference comparison and C speedup
        for r in case_results:
            if r.status != "ok":
                results.append(r)
                continue
            sp = (
                (np_time / max(r.wall_time_ms or 1e-9, 1e-9))
                if (r.engine == "statevector_c" and np_time is not None)
                else None
            )
            abs_err = (
                abs(r.expectation_value - ref_val)
                if (ref_val is not None and r.expectation_value is not None)
                else None
            )
            tol = case.atol_overrides.get(r.engine, max(1e-9, (r.error_bound or 0.0) + 1e-9))
            passed = (
                (math.isfinite(r.expectation_value) and abs_err <= tol)
                if (abs_err is not None and r.expectation_value is not None)
                else None
            )
            results.append(
                BenchmarkResult(
                    **{
                        **r.__dict__,
                        "speedup_vs_numpy": sp,
                        "max_abs_error": abs_err,
                        "agreement_passed": passed,
                    }
                )
            )

    return BenchmarkSuite(results=tuple(results), environment=env_info)


__all__ = [
    "BenchmarkCase",
    "BenchmarkResult",
    "BenchmarkSuite",
    "CircuitFamily",
    "EngineStatus",
    "run_simulator_benchmark",
]
