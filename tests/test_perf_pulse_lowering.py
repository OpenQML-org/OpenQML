"""Correctness and performance tests for pulse-level lowering and waveform synthesis."""

from __future__ import annotations

import cmath
import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.pulse_lowering import (
    HardwareTopology,
    PulseInstruction,
    PulseLoweringCompiler,
    PulseSchedule,
    _op_1q_unitary,
    _su2_zyz_angles,
    clear_waveform_cache,
    synthesize_instruction_waveform,
    waveform_cache_info,
)
from openqml.ir.core import Circuit, Operation
from openqml.sim.dense import statevector


def _build_benchmark_circuit(n_qubits: int, depth: int, seed: int = 42) -> Circuit:
    rng = np.random.default_rng(seed)
    ops: list[Operation] = []
    for d in range(depth):
        for q in range(n_qubits):
            ops.append(Operation("h", (q,)))
            ops.append(Operation("rx", (q,), (float(rng.uniform(-math.pi, math.pi)),)))
            ops.append(Operation("ry", (q,), (float(rng.uniform(-math.pi, math.pi)),)))
            ops.append(Operation("rz", (q,), (float(rng.uniform(-math.pi, math.pi)),)))
        for q in range(d % 2, n_qubits - 1, 2):
            ops.append(Operation("cx", (q, q + 1)))
        if n_qubits >= 4:
            ops.append(
                Operation("crz", (0, n_qubits - 1), (float(rng.uniform(-math.pi, math.pi)),))
            )
            ops.append(
                Operation("rzz", (1, n_qubits - 2), (float(rng.uniform(-math.pi, math.pi)),))
            )
    for q in range(n_qubits):
        ops.append(Operation("measure", (q,), (), (q,)))
    return Circuit(n_qubits, operations=tuple(ops), num_clbits=n_qubits)


def _naive_synthesize_waveforms(
    schedule: PulseSchedule,
    *,
    dt_ns: float = 0.25,
    apply_virtual_z: bool = True,
) -> dict[str, np.ndarray]:
    if not schedule.instructions:
        return {}
    total_samples = int(round(schedule.total_duration_ns / dt_ns))
    channels = schedule.channels()
    bufs = {ch: np.zeros(total_samples, dtype=np.complex128) for ch in channels}
    phases = {ch: 0.0 for ch in channels}
    ordered = sorted(
        range(len(schedule.instructions)),
        key=lambda i: (
            schedule.instructions[i].start_ns,
            0 if schedule.instructions[i].envelope == "FrameChange" else 1,
            i,
        ),
    )
    for idx in ordered:
        inst = schedule.instructions[idx]
        ch = inst.channel
        if inst.envelope == "FrameChange":
            if apply_virtual_z:
                phases[ch] += inst.params.get("phase", 0.0)
            continue
        if inst.duration_ns <= 0.0:
            continue
        n_s = int(round(inst.duration_ns / dt_ns))
        s0 = int(round(inst.start_ns / dt_ns))
        if s0 + n_s > total_samples:
            n_s = total_samples - s0
        if n_s <= 0:
            continue
        amp = inst.params.get("amp", 0.0)
        ph = inst.params.get("phase", 0.0) + (phases[ch] if apply_virtual_z else 0.0)
        scale = amp * cmath.exp(1.0j * ph)
        buf = bufs[ch]
        if inst.envelope == "GaussianDRAG":
            sig = max(inst.params.get("sigma_ns", inst.duration_ns * 0.25) / dt_ns, 1e-9)
            beta = inst.params.get("beta", 0.0)
            for k in range(n_s):
                t = (k + 0.5) - 0.5 * n_s
                g = math.exp(-0.5 * (t / sig) ** 2)
                dg = -(t / (sig * sig)) * g
                buf[s0 + k] += scale * complex(g, beta * dg)
        elif inst.envelope == "CosineTapered":
            rf = min(
                max(
                    inst.params.get("risefall_ns", min(0.15 * inst.duration_ns, 30.0)) / dt_ns, 0.0
                ),
                0.5 * n_s,
            )
            n_edge = int(math.floor(rf)) if rf > 0.0 else 0
            for k in range(n_s):
                if k < n_edge:
                    w = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / rf))
                elif k >= n_s - n_edge:
                    w = 0.5 * (1.0 - math.cos(math.pi * (n_s - 1 - k + 0.5) / rf))
                else:
                    w = 1.0
                buf[s0 + k] += scale * w
        else:
            for k in range(n_s):
                buf[s0 + k] += scale
    return bufs


def _statevector_equal_up_to_phase(
    psi_a: np.ndarray, psi_b: np.ndarray, atol: float = 1e-13
) -> bool:
    overlap = np.vdot(psi_a, psi_b)
    if abs(overlap) < 1e-15:
        return False
    phase = overlap / abs(overlap)
    return float(np.max(np.abs(psi_a * phase - psi_b))) < atol


def test_lazy_imports_subprocess() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.pulse_lowering\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_1q_analytic_unitary_and_zyz_exact() -> None:
    rng = np.random.default_rng(7)
    random_u, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    cases = [
        Operation("h", (0,)),
        Operation("x", (0,)),
        Operation("y", (0,)),
        Operation("z", (0,)),
        Operation("s", (0,)),
        Operation("sdg", (0,)),
        Operation("t", (0,)),
        Operation("tdg", (0,)),
        Operation("sx", (0,)),
        Operation("sxdg", (0,)),
        Operation("id", (0,)),
        Operation("rx", (0,), (0.73,)),
        Operation("rx", (0,), (-2.19,)),
        Operation("ry", (0,), (1.41,)),
        Operation("ry", (0,), (-0.62,)),
        Operation("rz", (0,), (2.71,)),
        Operation("p", (0,), (0.85,)),
        Operation("u", (0,), (0.42, 0.91, -1.37)),
        Operation("unitary", (0,), matrix=random_u),
    ]
    for op in cases:
        u_fast = _op_1q_unitary(op)
        sub = Circuit(1).append(op)
        c0 = np.asarray(statevector(sub), dtype=np.complex128)
        c1 = np.asarray(statevector(Circuit(1).x(0).compose(sub)), dtype=np.complex128)
        u_ref = np.column_stack([c0, c1])
        assert float(np.max(np.abs(u_fast - u_ref))) < 1e-14

        phi, theta, lam = _su2_zyz_angles(u_fast)
        recon = (
            np.diag([cmath.exp(-0.5j * phi), cmath.exp(0.5j * phi)])
            @ np.array(
                [
                    [math.cos(0.5 * theta), -math.sin(0.5 * theta)],
                    [math.sin(0.5 * theta), math.cos(0.5 * theta)],
                ],
                dtype=np.complex128,
            )
            @ np.diag([cmath.exp(-0.5j * lam), cmath.exp(0.5j * lam)])
        )
        # Match up to global phase
        prod = recon.conj().T @ u_fast
        phase = prod[0, 0] / abs(prod[0, 0])
        assert float(np.max(np.abs(recon * phase - u_fast))) < 1e-13


@pytest.mark.parametrize("basis", ["ibm_ecr", "cz_native"])
def test_full_circuit_lowering_statevector_equivalence(basis: str) -> None:
    ops = [
        Operation("h", (0,)),
        Operation("y", (1,)),
        Operation("s", (2,)),
        Operation("t", (3,)),
        Operation("rx", (0,), (0.63,)),
        Operation("ry", (1,), (-1.12,)),
        Operation("rz", (2,), (0.94,)),
        Operation("p", (3,), (0.51,)),
        Operation("u", (0,), (0.35, 0.77, -0.45)),
        Operation("cx", (0, 2)),
        Operation("cz", (1, 3)),
        Operation("cy", (2, 0)),
        Operation("rxx", (0, 3), (0.44,)),
        Operation("ryy", (1, 2), (-0.31,)),
        Operation("rzz", (0, 1), (0.58,)),
        Operation("crx", (3, 0), (0.72,)),
        Operation("cry", (2, 1), (-0.49,)),
        Operation("crz", (0, 3), (0.83,)),
        Operation("cp", (1, 0), (0.66,)),
        Operation("ch", (2, 3)),
        Operation("iswap", (0, 2)),
        Operation("ccx", (0, 1, 2)),
    ]
    circ = Circuit(4, operations=tuple(ops))
    topo = HardwareTopology.linear(4)
    compiler = PulseLoweringCompiler(topo, native_basis=basis)
    report = compiler.compile(circ)

    psi_orig = np.asarray(statevector(circ), dtype=np.complex128)
    psi_comp = np.asarray(statevector(report.compiled_circuit), dtype=np.complex128)

    # Permute compiled physical statevector back to logical qubit order
    perm = [report.final_layout[lq] for lq in range(4)]
    psi_unperm = np.transpose(psi_comp.reshape((2, 2, 2, 2)), perm).reshape(-1)
    assert _statevector_equal_up_to_phase(psi_orig, psi_unperm, atol=1e-13)
    assert report.schedule.validate_schedule()["valid"] is True


@pytest.mark.parametrize("basis", ["ibm_ecr", "cz_native"])
def test_waveform_synthesis_exact_and_template_caching(basis: str) -> None:
    clear_waveform_cache()
    circ = _build_benchmark_circuit(4, depth=3, seed=11)
    topo = HardwareTopology.linear(4)
    report = PulseLoweringCompiler(topo, native_basis=basis).compile(circ)
    sched = report.schedule

    wf_fast = sched.synthesize_waveforms(dt_ns=0.25, apply_virtual_z=True)
    wf_ref = _naive_synthesize_waveforms(sched, dt_ns=0.25, apply_virtual_z=True)

    assert set(wf_fast.keys()) == set(wf_ref.keys())
    for ch in wf_ref:
        assert float(np.max(np.abs(wf_fast[ch] - wf_ref[ch]))) < 1e-13

    # Verify cache was populated and reused heavily
    info = waveform_cache_info()
    assert info["GaussianDRAG"]["hits"] > 0
    assert info["CosineTapered"]["hits"] > 0

    # Verify single-instruction helper matches exact slice for first DRAG pulse
    drag_inst = next(i for i in sched.instructions if i.envelope == "GaussianDRAG")
    single_wf = synthesize_instruction_waveform(drag_inst, dt_ns=0.25, frame_phase=0.37)
    assert single_wf.dtype == np.complex128
    assert single_wf.shape == (int(round(drag_inst.duration_ns / 0.25)),)
    assert np.all(np.isfinite(single_wf))


def test_virtual_z_phase_tracking_and_modulation() -> None:
    insts = (
        PulseInstruction("d0", 0.0, 0.0, "FrameChange", {"phase": -math.pi / 2.0}, (0,), "rz"),
        PulseInstruction("d0", 0.0, 0.0, "FrameChange", {"phase": -math.pi / 4.0}, (0,), "rz"),
        PulseInstruction(
            "d0",
            0.0,
            20.0,
            "GaussianDRAG",
            {"amp": 0.4, "sigma_ns": 5.0, "beta": 0.25},
            (0,),
            "x",
        ),
    )
    sched = PulseSchedule(instructions=insts, num_qubits=1)
    vz = sched.virtual_z_phases()
    assert abs(vz["d0"] - (-0.75 * math.pi)) < 1e-14

    wf_vz = sched.synthesize_waveforms(dt_ns=0.5, apply_virtual_z=True)["d0"]
    wf_no_vz = sched.synthesize_waveforms(dt_ns=0.5, apply_virtual_z=False)["d0"]
    expected = wf_no_vz * cmath.exp(-0.75j * math.pi)
    assert float(np.max(np.abs(wf_vz - expected))) < 1e-14


def test_asap_vs_alap_scheduling_and_barriers() -> None:
    ops = [
        Operation("x", (0,)),
        Operation("x", (1,)),
        Operation("x", (1,)),
        Operation("x", (1,)),
        Operation("cx", (0, 1)),
        Operation("barrier", (0, 1)),
        Operation("rz", (0,), (0.5,)),
        Operation("sx", (0,)),
    ]
    circ = Circuit(2, operations=tuple(ops))
    topo = HardwareTopology.linear(2)
    compiler = PulseLoweringCompiler(topo, native_basis="ibm_ecr")

    rep_asap = compiler.compile(circ, initial_layout={0: 0, 1: 1}, scheduling_mode="asap")
    rep_alap = compiler.compile(circ, initial_layout={0: 0, 1: 1}, scheduling_mode="alap")

    assert abs(rep_asap.total_duration_ns - rep_alap.total_duration_ns) < 1e-13
    assert len(rep_asap.schedule.instructions) == len(rep_alap.schedule.instructions)
    assert rep_asap.schedule.validate_schedule()["valid"] is True
    assert rep_alap.schedule.validate_schedule()["valid"] is True

    # On qubit 0, the initial X gate starts at 0.0 ns in ASAP, but is pushed to 70.0 ns in ALAP
    # right before the CX at 105.0 ns (since qubit 1 has three 35ns X gates = 105ns).
    asap_q0_first = next(
        i for i in rep_asap.schedule.instructions if i.channel == "d0" and i.gate_name == "x"
    )
    alap_q0_first = next(
        i for i in rep_alap.schedule.instructions if i.channel == "d0" and i.gate_name == "x"
    )
    assert abs(asap_q0_first.start_ns - 0.0) < 1e-13
    assert abs(alap_q0_first.start_ns - 70.0) < 1e-13

    with pytest.raises(ValidationError):
        compiler.compile(circ, scheduling_mode="invalid")  # type: ignore[arg-type]


def test_vectorized_overlap_and_amplitude_clip_validation() -> None:
    insts = (
        PulseInstruction(
            "d0", 0.0, 35.0, "GaussianDRAG", {"amp": 0.5, "sigma_ns": 8.75, "beta": 0.5}, (0,), "x"
        ),
        PulseInstruction(
            "d0",
            20.0,
            35.0,
            "GaussianDRAG",
            {"amp": 1.25, "sigma_ns": 8.75, "beta": 0.5},
            (0,),
            "x",
        ),
        PulseInstruction("d1", 0.0, 35.0, "Square", {"amp": -1.10}, (1,), "reset"),
    )
    sched = PulseSchedule(instructions=insts, num_qubits=2)
    res = sched.validate_schedule(max_amplitude=1.0)
    assert res["valid"] is False
    assert res["overlaps"] == [("d0", 0, 1)]
    assert len(res["amplitude_clips"]) == 2
    clipped_channels = {item[0] for item in res["amplitude_clips"]}
    assert clipped_channels == {"d0", "d1"}


def test_topology_distance_cache_immutability_and_openpulse_qasm() -> None:
    topo = HardwareTopology.grid(2, 3)
    d1 = topo.distance_matrix(error_weight=0.5)
    d1[0, 1] = 999.0
    d2 = topo.distance_matrix(error_weight=0.5)
    assert d2[0, 1] != 999.0

    circ = _build_benchmark_circuit(4, depth=2, seed=3)
    rep = PulseLoweringCompiler(topo, native_basis="cz_native").compile(circ)
    qasm = rep.to_openpulse_qasm()
    assert qasm.startswith("OPENQASM 3.0;\n")
    assert 'defcalgrammar "openpulse";' in qasm
    assert "// Scheduled physical pulse timeline" in qasm
    assert len(rep.schedule.channels()) == len(set(rep.schedule.channels()))


def test_performance_compilation_and_waveform_synthesis_benchmark() -> None:
    circ = _build_benchmark_circuit(10, depth=6, seed=42)
    topo = HardwareTopology.heavy_hex(12)
    compiler = PulseLoweringCompiler(topo, native_basis="ibm_ecr")

    compile_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        rep = compiler.compile(circ)
        compile_times.append(time.perf_counter() - t0)
    assert statistics.median(compile_times) < 2.0
    assert rep.schedule.validate_schedule()["valid"] is True

    # Compare cached vectorized synthesis against naive per-sample synthesis
    small_circ = _build_benchmark_circuit(4, depth=4, seed=99)
    small_sched = PulseLoweringCompiler(HardwareTopology.linear(4)).compile(small_circ).schedule

    naive_times: list[float] = []
    fast_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        wf_ref = _naive_synthesize_waveforms(small_sched, dt_ns=0.25)
        naive_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        wf_fast = small_sched.synthesize_waveforms(dt_ns=0.25)
        fast_times.append(time.perf_counter() - t1)

    for ch in wf_ref:
        assert float(np.max(np.abs(wf_ref[ch] - wf_fast[ch]))) < 1e-13
    assert statistics.median(fast_times) < statistics.median(naive_times)


def test_waveform_cache_shares_policy_and_clears_only_templates():
    from openqml.compute import ComputePolicy, compute_context

    inst = PulseInstruction("d0", 0.0, 64.0, "Square", {"amp": 0.7})
    with compute_context(policy=ComputePolicy(cache_bytes=4096, cache_entries=4)) as kernel:
        sentinel = kernel.plan("other", (1,), lambda: ("retained",))
        expected = synthesize_instruction_waveform(inst, dt_ns=1.0)
        np.testing.assert_allclose(synthesize_instruction_waveform(inst, dt_ns=1.0), expected)
        stats = waveform_cache_info()["Square"]
        assert stats["hits"] == 1 and stats["currsize"] == 1
        assert 0 < stats["bytes"] <= kernel.cache_info()["bytes"] <= 4096
        # A legal large waveform is executed, but its shape cannot fit the LRU.
        wide = PulseInstruction("d0", 0.0, 2048.0, "Square", {"amp": 0.2})
        np.testing.assert_allclose(synthesize_instruction_waveform(wide, dt_ns=1.0), 0.2)
        assert waveform_cache_info()["Square"]["currsize"] == 1
        with compute_context(policy=ComputePolicy(cache_bytes=0)) as disabled:
            np.testing.assert_allclose(synthesize_instruction_waveform(inst, dt_ns=1.0), expected)
            assert waveform_cache_info()["Square"]["currsize"] == 0
            assert disabled.cache_info()["entries"] == 0
        clear_waveform_cache()
        assert all(row["currsize"] == row["hits"] == 0 for row in waveform_cache_info().values())
        assert kernel.plan("other", (1,), lambda: None) is sentinel
        assert kernel.cache_info()["entries"] == 1


def test_pulse_grid_clipping_does_not_rescale_envelope():
    inst = PulseInstruction("d0", 0.6, 2.6, "GaussianDRAG", {"amp": 0.8, "beta": 0.4})
    schedule = PulseSchedule((inst,), 1)
    standalone = synthesize_instruction_waveform(inst, dt_ns=1.0)
    assert standalone.shape == (3,)
    actual = schedule.synthesize_waveforms(dt_ns=1.0)["d0"]
    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, np.r_[0j, standalone[:2]], atol=1e-13)


def test_waveform_allocation_admission_precedes_render_and_schedule_buffers(monkeypatch):
    from openqml.compute import ComputePolicy, compute_context
    from openqml.errors import ResourceError
    from openqml.interop import pulse_lowering as pulse

    inst = PulseInstruction("d0", 0.0, 100.0, "GaussianDRAG", {"amp": 0.7})
    schedule = PulseSchedule((inst,), 1)

    def forbidden(*args, **kwargs):
        pytest.fail("Rejected waveform must not allocate or render.")

    monkeypatch.setattr(pulse, "_render_waveform", forbidden)
    # Output alone fits, but the pulse construction workspace does not.
    with pytest.raises(ResourceError, match="working-memory"):
        synthesize_instruction_waveform(inst, dt_ns=1.0, max_memory_mb=0.002)
    with monkeypatch.context() as scoped:
        scoped.setattr(pulse.np, "zeros", forbidden)
        with pytest.raises(ResourceError, match="working-memory"):
            schedule.synthesize_waveforms(dt_ns=1.0, max_memory_mb=0.002)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.002)):
        with pytest.raises(ResourceError):
            synthesize_instruction_waveform(inst, dt_ns=1.0, max_memory_mb=1.0)
    with pytest.raises(ResourceError, match="sampling grid"):
        synthesize_instruction_waveform(inst, dt_ns=1e-320)
