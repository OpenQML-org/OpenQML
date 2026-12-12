"""Correctness, structural equivalence, and performance tests for FTQC lattice surgery."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop import ftqc_lattice
from openqml.interop.ftqc_lattice import (
    FTQCResourceReport,
    LatticeSurgeryCompiler,
    MagicStateFactorySpec,
    _CliffordPauliFrame,
    _compound_failure_probability,
    _surface_code_logical_error_per_cycle,
)
from openqml.ir.core import CircuitBuilder, Parameter


# Reference dense GF(2) tableau for exact differential verification


class _ReferenceDenseCliffordFrame:
    def __init__(self, num_qubits: int) -> None:
        self.n = num_qubits
        self.tableau = np.eye(2 * num_qubits, dtype=np.uint8)
        self.signs = np.zeros(2 * num_qubits, dtype=np.uint8)

    @staticmethod
    def _pauli_mul_i_exp(vec_a: np.ndarray, vec_b: np.ndarray, n: int) -> int:
        xa = vec_a[:n].astype(np.int64)
        za = vec_a[n:].astype(np.int64)
        xb = vec_b[:n].astype(np.int64)
        zb = vec_b[n:].astype(np.int64)
        xc = xa ^ xb
        zc = za ^ zb
        return int(np.sum(xa * za + xb * zb + 2 * za * xb - xc * zc)) & 3

    def _mul(
        self,
        vec_a: np.ndarray,
        sign_a: int,
        vec_b: np.ndarray,
        sign_b: int,
        extra_i_power: int = 0,
    ) -> tuple[np.ndarray, int]:
        e = self._pauli_mul_i_exp(vec_a, vec_b, self.n)
        total_i = (extra_i_power + e + 2 * (int(sign_a) & 1) + 2 * (int(sign_b) & 1)) & 3
        return (vec_a ^ vec_b), (total_i >> 1) & 1

    def apply_gate(self, name: str, qubits: tuple[int, ...]) -> None:
        n = self.n
        if name == "id":
            return
        if name == "x":
            self.signs[n + qubits[0]] ^= 1
        elif name == "y":
            self.signs[qubits[0]] ^= 1
            self.signs[n + qubits[0]] ^= 1
        elif name == "z":
            self.signs[qubits[0]] ^= 1
        elif name == "h":
            q = qubits[0]
            self.tableau[[q, n + q]] = self.tableau[[n + q, q]]
            self.signs[q], self.signs[n + q] = self.signs[n + q], self.signs[q]
        elif name == "s":
            q = qubits[0]
            v, s = self._mul(self.tableau[q], int(self.signs[q]), self.tableau[n + q], int(self.signs[n + q]), 3)
            self.tableau[q], self.signs[q] = v, s
        elif name == "sdg":
            q = qubits[0]
            v, s = self._mul(self.tableau[q], int(self.signs[q]), self.tableau[n + q], int(self.signs[n + q]), 1)
            self.tableau[q], self.signs[q] = v, s
        elif name == "sx":
            q = qubits[0]
            self.apply_gate("h", (q,))
            self.apply_gate("s", (q,))
            self.apply_gate("h", (q,))
        elif name == "sxdg":
            q = qubits[0]
            self.apply_gate("h", (q,))
            self.apply_gate("sdg", (q,))
            self.apply_gate("h", (q,))
        elif name == "cx":
            c, t = qubits
            vx, sx = self._mul(self.tableau[c], int(self.signs[c]), self.tableau[t], int(self.signs[t]))
            vz, sz = self._mul(self.tableau[n + c], int(self.signs[n + c]), self.tableau[n + t], int(self.signs[n + t]))
            self.tableau[c], self.signs[c] = vx, sx
            self.tableau[n + t], self.signs[n + t] = vz, sz
        elif name == "cz":
            a, b = qubits
            va, sa = self._mul(self.tableau[a], int(self.signs[a]), self.tableau[n + b], int(self.signs[n + b]))
            vb, sb = self._mul(self.tableau[n + a], int(self.signs[n + a]), self.tableau[b], int(self.signs[b]))
            self.tableau[a], self.signs[a] = va, sa
            self.tableau[b], self.signs[b] = vb, sb
        elif name == "cy":
            c, t = qubits
            self.apply_gate("sdg", (t,))
            self.apply_gate("cx", (c, t))
            self.apply_gate("s", (t,))
        elif name == "swap":
            a, b = qubits
            self.tableau[[a, b]] = self.tableau[[b, a]]
            self.signs[a], self.signs[b] = self.signs[b], self.signs[a]
            self.tableau[[n + a, n + b]] = self.tableau[[n + b, n + a]]
            self.signs[n + a], self.signs[n + b] = self.signs[n + b], self.signs[n + a]
        elif name == "iswap":
            a, b = qubits
            self.apply_gate("s", (a,))
            self.apply_gate("s", (b,))
            self.apply_gate("cz", (a, b))
            self.apply_gate("swap", (a, b))

    def conjugate_pauli(self, pauli_ops: tuple[tuple[int, str], ...]) -> tuple[int, str, tuple[int, ...]]:
        n = self.n
        vec = np.zeros(2 * n, dtype=np.uint8)
        i_power = 0
        for q, axis in pauli_ops:
            if axis == "X":
                fv, fs = self.tableau[q], int(self.signs[q])
            elif axis == "Z":
                fv, fs = self.tableau[n + q], int(self.signs[n + q])
            elif axis == "Y":
                fv, fs = self._mul(self.tableau[q], int(self.signs[q]), self.tableau[n + q], int(self.signs[n + q]), 1)
            else:
                continue
            e = self._pauli_mul_i_exp(vec, fv, n)
            i_power = (i_power + e + 2 * (fs & 1)) & 3
            vec = vec ^ fv
        sign = -1 if (i_power & 3) == 2 else 1
        chars = []
        active = []
        for idx in range(n):
            xb = int(vec[idx])
            zb = int(vec[n + idx])
            if xb == 0 and zb == 0:
                chars.append("I")
            elif xb == 1 and zb == 0:
                chars.append("X")
                active.append(idx)
            elif xb == 0 and zb == 1:
                chars.append("Z")
                active.append(idx)
            else:
                chars.append("Y")
                active.append(idx)
        return sign, "".join(chars), tuple(active)


def _reference_distance_search(
    compiler: LatticeSurgeryCompiler,
    report: FTQCResourceReport,
) -> tuple[int, int, float, int]:
    """Scalar reference implementation of the surface-code distance sweep."""
    total_t = report.total_t_count
    total_logical_cycles = max(1, sum(inst.logical_cycles for inst in report.instructions))
    p_synth = (
        _compound_failure_probability(report.synthesis_error_rate, report.continuous_rotation_count)
        if report.continuous_rotation_count > 0
        else 0.0
    )
    remaining = (compiler.target_logical_error_rate - p_synth) / max(1e-300, 1.0 - p_synth)
    distill_levels = compiler._select_distillation_levels(total_t, remaining / 2.0)

    for d in range(3, compiler.max_code_distance + 1, 2):
        circuit_code_cycles = total_logical_cycles * d
        if total_t > 0:
            if compiler.num_factories is not None:
                n_factories = compiler.num_factories
            elif compiler.auto_scale_factories:
                probe = MagicStateFactorySpec(
                    protocol=compiler.distillation_protocol,
                    input_error_rate=compiler.physical_error_rate,
                    code_distance=d,
                    levels=distill_levels,
                    num_factories=1,
                )
                rounds_single = int(math.ceil(total_t / probe.outputs_per_round))
                raw_distill_cycles = rounds_single * probe.distillation_cycles
                n_factories = max(1, int(math.ceil(raw_distill_cycles / max(1, circuit_code_cycles))))
            else:
                n_factories = 1
            factory = MagicStateFactorySpec(
                protocol=compiler.distillation_protocol,
                input_error_rate=compiler.physical_error_rate,
                code_distance=d,
                levels=distill_levels,
                num_factories=n_factories,
            )
            rounds_needed = int(math.ceil(total_t / (factory.num_factories * factory.outputs_per_round)))
            distill_code_cycles = rounds_needed * factory.distillation_cycles
            total_code_cycles = max(circuit_code_cycles, distill_code_cycles)
            p_magic = _compound_failure_probability(factory.output_error_rate, total_t)
        else:
            n_factories = 0
            total_code_cycles = circuit_code_cycles
            p_magic = 0.0

        p_l = _surface_code_logical_error_per_cycle(
            d, compiler.physical_error_rate, compiler.threshold_error_rate
        )
        p_mem = _compound_failure_probability(p_l, (report.data_tiles + report.routing_tiles) * total_code_cycles)
        p_total = (
            p_mem
            + p_magic
            + p_synth
            - p_mem * p_magic
            - p_mem * p_synth
            - p_magic * p_synth
            + p_mem * p_magic * p_synth
        )
        if p_total <= compiler.target_logical_error_rate:
            return d, total_code_cycles, float(p_total), n_factories
    raise AssertionError("Reference search failed to find valid distance.")


def _make_clifford_t_circuit(num_qubits: int, depth: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    b = CircuitBuilder(num_qubits)
    cliff1 = ["h", "s", "sdg", "x", "y", "z", "sx", "sxdg"]
    cliff2 = ["cx", "cz", "cy", "swap", "iswap"]
    for _ in range(depth):
        for q in range(num_qubits):
            getattr(b, cliff1[int(rng.integers(0, len(cliff1)))])(q)
        perm = rng.permutation(num_qubits)
        for i in range(0, num_qubits - 1, 2):
            getattr(b, cliff2[int(rng.integers(0, len(cliff2)))])(int(perm[i]), int(perm[i + 1]))
        for q in range(0, num_qubits, 3):
            r = int(rng.integers(0, 4))
            if r == 0:
                b.t(q)
            elif r == 1:
                b.tdg(q)
            elif r == 2:
                b.rz(float(rng.uniform(-math.pi, math.pi)), q)
            else:
                b.rzz(float(rng.uniform(-math.pi, math.pi)), q, (q + 1) % num_qubits)
    return b.build()


# 1. Lazy import discipline


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.interop, openqml.interop.ftqc_lattice; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Unexpectedly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# 2. Bit-packed _CliffordPauliFrame exact equivalence across word boundaries


@pytest.mark.parametrize("num_qubits", [1, 2, 7, 16, 65, 130])
def test_bitpacked_clifford_frame_matches_dense_reference(num_qubits: int) -> None:
    rng = np.random.default_rng(1000 + num_qubits)
    cliff1 = ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg"]
    cliff2 = ["cx", "cz", "cy", "swap", "iswap"]

    fast = _CliffordPauliFrame(num_qubits)
    ref = _ReferenceDenseCliffordFrame(num_qubits)

    n_gates = 120 if num_qubits <= 16 else 250
    for _ in range(n_gates):
        if num_qubits == 1 or rng.random() < 0.55:
            g = cliff1[int(rng.integers(0, len(cliff1)))]
            q = (int(rng.integers(0, num_qubits)),)
        else:
            g = cliff2[int(rng.integers(0, len(cliff2)))]
            q0, q1 = rng.choice(num_qubits, size=2, replace=False)
            q = (int(q0), int(q1))
        fast.apply_clifford_gate(g, q)
        ref.apply_gate(g, q)

    np.testing.assert_array_equal(fast.tableau, ref.tableau)
    np.testing.assert_array_equal(fast.signs, ref.signs)

    # Verify single-qubit and multi-qubit Pauli conjugations (X, Y, Z, sparse & dense)
    axes = ("X", "Y", "Z")
    for _ in range(25):
        k = int(rng.integers(1, min(4, num_qubits) + 1))
        qs = rng.choice(num_qubits, size=k, replace=False)
        ops = tuple((int(q), axes[int(rng.integers(0, 3))]) for q in qs)
        assert fast.conjugate_pauli(ops) == ref.conjugate_pauli(ops)

    # Verify empty/identity Pauli conjugation
    assert fast.conjugate_pauli(()) == (1, "I" * num_qubits, ())


def test_bitpacked_pauli_commutation_symplectic_inner_product() -> None:
    rng = np.random.default_rng(77)
    n = 90
    for _ in range(200):
        xa_bits = rng.integers(0, 2, size=n, dtype=np.uint8)
        za_bits = rng.integers(0, 2, size=n, dtype=np.uint8)
        xb_bits = rng.integers(0, 2, size=n, dtype=np.uint8)
        zb_bits = rng.integers(0, 2, size=n, dtype=np.uint8)
        xa = sum(int(xa_bits[i]) << i for i in range(n))
        za = sum(int(za_bits[i]) << i for i in range(n))
        xb = sum(int(xb_bits[i]) << i for i in range(n))
        zb = sum(int(zb_bits[i]) << i for i in range(n))
        expected = (int(np.sum((xa_bits & zb_bits) ^ (za_bits & xb_bits))) & 1) == 0
        assert _CliffordPauliFrame.pauli_commutes(xa, za, xb, zb) is expected


def test_bitpacked_disentangled_and_reset_behavior() -> None:
    frame = _CliffordPauliFrame(5)
    frame.apply_h(0)
    frame.apply_s(0)
    assert frame.is_qubit_disentangled(0)
    frame.reset_qubit(0)
    assert frame.conjugate_pauli(((0, "X"),)) == (1, "XIIII", (0,))
    assert frame.conjugate_pauli(((0, "Z"),)) == (1, "ZIIII", (0,))

    frame.apply_h(1)
    frame.apply_cx(1, 3)
    assert not frame.is_qubit_disentangled(1)
    assert not frame.is_qubit_disentangled(3)
    assert frame.is_qubit_disentangled(2)
    with pytest.raises(ValidationError):
        frame.reset_qubit(1)


# 3. Vectorized resource estimation & full compilation equivalence


@pytest.mark.parametrize("protocol", ["15-to-1", "20-to-4"])
@pytest.mark.parametrize("auto_scale", [False, True])
def test_vectorized_distance_sweep_matches_scalar_reference(
    protocol: str, auto_scale: bool
) -> None:
    circ = _make_clifford_t_circuit(12, 8, seed=19)
    for target_err in (1e-4, 1e-7, 1e-11, 1e-16):
        comp = LatticeSurgeryCompiler(
            physical_error_rate=2e-3,
            threshold_error_rate=0.01,
            target_logical_error_rate=target_err,
            distillation_protocol=protocol,
            auto_scale_factories=auto_scale,
            max_code_distance=201,
        )
        rep = comp.compile(circ)
        ref_d, ref_cycles, ref_err, ref_factories = _reference_distance_search(comp, rep)
        assert rep.code_distance == ref_d
        assert rep.total_code_cycles == ref_cycles
        assert math.isclose(rep.estimated_logical_error_rate, ref_err, rel_tol=1e-14, abs_tol=0.0)
        assert rep.magic_state_factory is not None
        assert rep.magic_state_factory.num_factories == ref_factories
        assert rep.estimated_logical_error_rate <= target_err


def test_compile_all_gate_families_and_symbolic_parameters() -> None:
    theta = Parameter("theta")
    b = CircuitBuilder(4)
    b.h(0).s(1).cx(0, 1).cz(1, 2).swap(2, 3).iswap(0, 3)
    b.t(0).tdg(1)
    b.rx(0.0, 0).ry(math.pi, 1).rz(math.pi / 2.0, 2).p(math.pi / 4.0, 3)
    b.rx(0.37, 0).ry(theta, 1)
    b.rxx(math.pi / 2.0, 0, 1).ryy(math.pi / 4.0, 1, 2).rzz(0.61, 2, 3)
    b.crx(math.pi / 2.0, 0, 1).cry(math.pi, 1, 2).crz(0.5, 2, 3).cp(math.pi / 2.0, 0, 3)
    b.u(0.3, math.pi / 2.0, math.pi / 4.0, 2)
    b.ccx(0, 1, 2).cswap(0, 2, 3).ch(1, 3)
    b.barrier(0, 1, 2, 3)
    b.measure(0).measure(1).measure(2).measure(3)
    circ = b.build()

    comp = LatticeSurgeryCompiler(
        physical_error_rate=1e-3,
        target_logical_error_rate=1e-8,
        auto_scale_factories=True,
    )
    rep = comp.compile(circ)
    ref_d, ref_cycles, ref_err, ref_factories = _reference_distance_search(comp, rep)
    assert rep.code_distance == ref_d
    assert rep.total_code_cycles == ref_cycles
    assert math.isclose(rep.estimated_logical_error_rate, ref_err, rel_tol=1e-14)
    assert rep.magic_state_factory is not None
    assert rep.magic_state_factory.num_factories == ref_factories
    assert rep.to_dict()["num_instructions"] == len(rep.instructions)


def test_compile_pure_clifford_circuit_no_factory() -> None:
    b = CircuitBuilder(8)
    for i in range(8):
        b.h(i)
    for i in range(7):
        b.cx(i, i + 1)
    circ = b.build()

    comp = LatticeSurgeryCompiler(target_logical_error_rate=1e-9)
    rep = comp.compile(circ)
    assert rep.total_t_count == 0
    assert rep.magic_state_factory is None
    assert rep.factory_physical_qubits == 0
    assert len(rep.instructions) == 8  # terminal PBC measurements
    ref_d, ref_cycles, ref_err, _ = _reference_distance_search(comp, rep)
    assert rep.code_distance == ref_d
    assert rep.total_code_cycles == ref_cycles
    assert math.isclose(rep.estimated_logical_error_rate, ref_err, rel_tol=1e-14)


def test_compile_validation_errors_preserved() -> None:
    circ = _make_clifford_t_circuit(4, 4, seed=5)
    comp_tight = LatticeSurgeryCompiler(
        physical_error_rate=4e-3,
        threshold_error_rate=0.01,
        target_logical_error_rate=1e-15,
        max_code_distance=5,
    )
    with pytest.raises(ValidationError):
        comp_tight.compile(circ)


# 4. Performance regression smoke tests


def test_perf_large_clifford_t_compilation_and_sweep() -> None:
    circ_48 = _make_clifford_t_circuit(48, 30, seed=42)
    comp = LatticeSurgeryCompiler(
        auto_scale_factories=True,
        max_code_distance=101,
        target_logical_error_rate=1e-12,
    )
    t0 = time.perf_counter()
    rep = comp.compile(circ_48)
    dt_compile = time.perf_counter() - t0
    assert rep.code_distance >= 3
    assert dt_compile < 1.0  # typically ~5-15 ms

    circ_small = _make_clifford_t_circuit(8, 5, seed=42)
    t0 = time.perf_counter()
    for exp in range(4, 24):
        comp_s = LatticeSurgeryCompiler(
            physical_error_rate=3e-3,
            threshold_error_rate=0.01,
            target_logical_error_rate=10.0 ** (-exp),
            auto_scale_factories=True,
            max_code_distance=201,
        )
        r = comp_s.compile(circ_small)
        assert r.estimated_logical_error_rate <= 10.0 ** (-exp)
    dt_sweep = time.perf_counter() - t0
    assert dt_sweep < 1.0  # typically ~5-10 ms
