"""Wave 4: Cross-Module Randomized Differential Fuzzing & Property-Based Invariant Audit.

Deterministic-seed adversarial differential fuzzing across OpenQML's independent engines:
1. Simulator Cross-Engine Parity (dense, density, mps, hpc_batch, pauli_prop)
2. Compiler & Pass Semantic Equivalence (simplify, fuse_pauli_rotations, optimize_zx,
   phase_folding, transpile_to_basis, transpile, OpenQASM 3 round-trip)
3. Autodiff Cross-Method & Cross-Framework Parity (adjoint, parameter_shift,
   central finite differences, PyTorch autograd, JAX jax.grad, HPCBatch vjp_batch)
4. Quant Finance Cross-Solver Consistency (QuantPortfolioOptimizer,
   optimize_cardinality_portfolio, allocate, QuantRiskEstimator, VaR/CVaR invariants)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import openqml as oq
from openqml import autodiff, interop, ir, sim
from openqml.interop import qasm_roundtrip
from openqml.ir import compiler, pauli_fusion, phase_folding, zx_opt
from openqml.sim.pauli_prop import PauliPropagationPlan

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

from openqml.qml.interfaces import jax as oq_jax  # noqa: E402
from openqml.qml.interfaces import torch as oq_torch  # noqa: E402

# ---------------------------------------------------------------------------
# Deterministic random generators & equivalence helpers
# ---------------------------------------------------------------------------


def _make_random_circuit(
    n_qubits: int,
    depth: int,
    rng: np.random.Generator,
    *,
    gate_profile: str = "pauli_prop",
) -> ir.Circuit:
    """Generate a random Clifford + rotation + multi-qubit circuit."""
    c = ir.Circuit(n_qubits)
    for _ in range(depth):
        q = int(rng.integers(0, n_qubits))
        r = float(rng.random())
        if gate_profile == "rich" and n_qubits >= 3 and r < 0.10:
            qs = rng.choice(n_qubits, size=3, replace=False)
            if rng.random() < 0.5:
                c = c.ccx(int(qs[0]), int(qs[1]), int(qs[2]))
            else:
                c = c.cswap(int(qs[0]), int(qs[1]), int(qs[2]))
        elif n_qubits >= 2 and r < 0.40:
            q2 = int((q + rng.integers(1, n_qubits)) % n_qubits)
            if gate_profile == "pauli_prop":
                g2 = str(rng.choice(["cx", "cy", "cz", "swap", "iswap", "rxx", "ryy", "rzz"]))
            elif gate_profile == "phase_poly":
                g2 = str(rng.choice(["cx", "cz", "rzz", "swap"]))
            else:
                g2 = str(
                    rng.choice(
                        [
                            "cx",
                            "cy",
                            "cz",
                            "swap",
                            "iswap",
                            "rxx",
                            "ryy",
                            "rzz",
                            "cp",
                            "crx",
                            "cry",
                            "crz",
                            "ch",
                        ]
                    )
                )
            angle = float(rng.uniform(-math.pi, math.pi))
            if g2 in {"cx", "cy", "cz", "swap", "iswap", "ch"}:
                c = getattr(c, g2)(q, q2)
            else:
                c = getattr(c, g2)(angle, q, q2)
        else:
            if gate_profile == "phase_poly":
                g1 = str(rng.choice(["z", "s", "sdg", "t", "tdg", "rz", "p", "h", "x"]))
            else:
                g1 = str(
                    rng.choice(
                        [
                            "h",
                            "x",
                            "y",
                            "z",
                            "s",
                            "sdg",
                            "t",
                            "tdg",
                            "sx",
                            "sxdg",
                            "rx",
                            "ry",
                            "rz",
                            "p",
                            "u",
                        ]
                    )
                )
            if g1 == "u":
                c = c.u(
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    q,
                )
            elif g1 in {"rx", "ry", "rz", "p"}:
                c = getattr(c, g1)(float(rng.uniform(-math.pi, math.pi)), q)
            else:
                c = getattr(c, g1)(q)
    return c


def _random_pauli_string(n_qubits: int, rng: np.random.Generator) -> ir.PauliString:
    paulis = "".join(rng.choice(["I", "X", "Y", "Z"], size=n_qubits))
    if paulis == "I" * n_qubits:
        paulis = "Z" + "I" * (n_qubits - 1)
    return ir.PauliString(paulis)


def _random_hamiltonian(
    n_qubits: int, rng: np.random.Generator, n_terms: int = 3
) -> ir.Hamiltonian:
    terms = []
    for _ in range(n_terms):
        ps = "".join(rng.choice(["I", "X", "Y", "Z"], size=n_qubits))
        coeff = float(rng.uniform(-1.2, 1.2))
        if abs(coeff) < 0.1:
            coeff = 0.5
        terms.append(ir.PauliString(ps, coeff))
    return ir.Hamiltonian(tuple(terms))


def _state_error_up_to_global_phase(sv1: np.ndarray, sv2: np.ndarray) -> float:
    v1 = np.asarray(sv1, dtype=np.complex128).reshape(-1)
    v2 = np.asarray(sv2, dtype=np.complex128).reshape(-1)
    overlap = np.vdot(v1, v2)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-12 else 1.0
    return float(np.max(np.abs(v1 * phase - v2)))


def _circuit_unitary(c: ir.Circuit, bindings: dict[str, float] | None = None) -> np.ndarray:
    c_bound = c.bind(bindings) if bindings is not None else c
    n = c_bound.num_qubits
    dim = 1 << n
    U = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        prep = ir.Circuit(n)
        for q in range(n):
            if (col >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        U[:, col] = np.asarray(sim.statevector(prep.compose(c_bound)), dtype=np.complex128)
    return U


def _unitary_error_up_to_global_phase(U1: np.ndarray, U2: np.ndarray) -> float:
    ip = np.vdot(U1, U2)
    phase = ip / abs(ip) if abs(ip) > 1e-12 else 1.0
    return float(np.max(np.abs(U1 * phase - U2)))


def _unpermute_statevector(
    sv: np.ndarray, final_layout: dict[int, int], n_qubits: int
) -> np.ndarray:
    tensor = np.asarray(sv, dtype=np.complex128).reshape((2,) * n_qubits)
    axes = [final_layout[logical] for logical in range(n_qubits)]
    return np.transpose(tensor, axes).reshape(-1)


def _make_random_param_circuit(
    n_qubits: int,
    n_params: int,
    depth: int,
    rng: np.random.Generator,
    *,
    allow_controlled: bool = True,
    allow_nonlinear: bool = True,
) -> tuple[ir.Circuit, list[str]]:
    params = [ir.Parameter(f"p{k}") for k in range(n_params)]
    c = ir.Circuit(n_qubits)
    for k, p in enumerate(params):
        q = k % n_qubits
        g = ("rx", "ry", "rz")[k % 3]
        c = getattr(c, g)(p, q)

    for _ in range(depth):
        q = int(rng.integers(0, n_qubits))
        if n_qubits >= 2 and rng.random() < 0.40:
            q2 = int((q + rng.integers(1, n_qubits)) % n_qubits)
            choices = ["cx", "cz", "rxx", "ryy", "rzz"]
            if allow_controlled:
                choices.extend(["crx", "cry", "crz", "cp"])
            g2 = str(rng.choice(choices))
            if g2 in {"cx", "cz"}:
                c = getattr(c, g2)(q, q2)
            else:
                pA = params[int(rng.integers(0, n_params))]
                pB = params[int(rng.integers(0, n_params))]
                if allow_nonlinear and rng.random() < 0.25:
                    expr = 0.5 * (pA * pB) + float(rng.uniform(-0.5, 0.5))
                else:
                    expr = (
                        float(rng.uniform(-1.5, 1.5)) * pA
                        + float(rng.uniform(-1.0, 1.0)) * pB
                        + float(rng.uniform(-0.5, 0.5))
                    )
                c = getattr(c, g2)(expr, q, q2)
        else:
            g1 = str(rng.choice(["rx", "ry", "rz", "p", "u", "h", "s", "t"]))
            if g1 in {"h", "s", "t"}:
                c = getattr(c, g1)(q)
            elif g1 == "u":
                pA = params[int(rng.integers(0, n_params))]
                pB = params[int(rng.integers(0, n_params))]
                c = c.u(pA, pA + 0.5 * pB, -0.7 * pB, q)
            else:
                pA = params[int(rng.integers(0, n_params))]
                pB = params[int(rng.integers(0, n_params))]
                if allow_nonlinear and rng.random() < 0.25:
                    expr = 0.4 * (pA * pA) - 0.6 * pB + 0.2
                else:
                    expr = float(rng.uniform(-1.8, 1.8)) * pA + float(rng.uniform(-0.9, 0.9)) * pB
                c = getattr(c, g1)(expr, q)

    used = sorted(c.parameters)
    return c, used


def _central_finite_diff_vjp(
    circuit: ir.Circuit,
    observables: list[ir.PauliString | ir.Hamiltonian],
    bindings: dict[str, float],
    cotangent: np.ndarray,
    param_names: list[str],
    eps: float = 1e-6,
) -> np.ndarray:
    grad = np.zeros(len(param_names), dtype=np.float64)
    for k, pname in enumerate(param_names):
        bp = dict(bindings)
        bm = dict(bindings)
        bp[pname] = bindings[pname] + eps
        bm[pname] = bindings[pname] - eps
        ep = np.asarray(sim.expectations(circuit, observables, bp), dtype=np.float64)
        em = np.asarray(sim.expectations(circuit, observables, bm), dtype=np.float64)
        grad[k] = float(np.dot(cotangent, (ep - em) / (2.0 * eps)))
    return grad


# ===========================================================================
# Differential Suite 1: Simulator Cross-Engine Parity
# ===========================================================================


class TestDifferentialSimulatorParity:
    @pytest.mark.parametrize("seed", list(range(30)))
    def test_five_engine_parity_random_circuits(self, seed: int) -> None:
        """Exact parity (atol=1e-9) across dense, density, mps, hpc_batch, and pauli_prop."""
        rng = np.random.default_rng(1000 + seed)
        n_qubits = (seed % 5) + 1  # spans 1..5 qubits evenly
        depth = int(rng.integers(5, 13))
        circuit = _make_random_circuit(n_qubits, depth, rng, gate_profile="pauli_prop")
        obs_ps = _random_pauli_string(n_qubits, rng)
        obs_ham = _random_hamiltonian(n_qubits, rng, n_terms=3)
        observables = [obs_ps, obs_ham]

        # 1. Dense statevector & expectations
        sv = np.asarray(sim.statevector(circuit), dtype=np.complex128)
        assert abs(float(np.linalg.norm(sv)) - 1.0) < 1e-12
        exp_dense = np.asarray(sim.expectations(circuit, observables), dtype=np.float64)

        # 2. Density matrix (noiseless): rho == |psi><psi|
        rho = np.asarray(sim.density_matrix(circuit), dtype=np.complex128)
        rho_expected = np.outer(sv, np.conj(sv))
        assert np.allclose(rho, rho_expected, atol=1e-9), (
            f"seed={seed}: density_matrix diverged from |psi><psi|, "
            f"max_err={np.max(np.abs(rho - rho_expected)):.3e}"
        )

        # 3. MPS (exact bond dim 2**n_qubits)
        mps = sim.MPSBackend(max_bond_dimension=1 << n_qubits)
        mps_readout = mps.readout(circuit, observables)
        exp_mps = np.asarray(mps_readout.values, dtype=np.float64)
        assert np.allclose(exp_mps, exp_dense, atol=1e-9), (
            f"seed={seed}: MPS diverged from dense: {exp_mps} vs {exp_dense}"
        )

        # 4. HPCBatchSimulator
        hpc = sim.HPCBatchSimulator()
        exp_hpc = np.asarray(
            hpc.run_batch(circuit, [{}], observables=observables), dtype=np.float64
        )[0]
        assert np.allclose(exp_hpc, exp_dense, atol=1e-9), (
            f"seed={seed}: HPCBatchSimulator diverged from dense: {exp_hpc} vs {exp_dense}"
        )

        # 5. PauliPropagation (untruncated: tau=0.0, w_max=None)
        exp_pp = np.array(
            [
                PauliPropagationPlan(circuit, obs, tau=0.0, w_max=None, max_terms=200000)
                .run()
                .expectation
                for obs in observables
            ],
            dtype=np.float64,
        )
        assert np.allclose(exp_pp, exp_dense, atol=1e-9), (
            f"seed={seed}: PauliPropagation diverged from dense: {exp_pp} vs {exp_dense}"
        )

    @pytest.mark.parametrize("seed", list(range(15)))
    def test_four_engine_rich_controlled_gates_parity(self, seed: int) -> None:
        """Exact parity (atol=1e-9) on rich controlled-gate circuits across dense, density, mps,
        hpc_batch.
        """
        rng = np.random.default_rng(1500 + seed)
        n_qubits = (seed % 4) + 2  # 2..5 qubits
        depth = int(rng.integers(6, 14))
        c = ir.Circuit(n_qubits)
        for _ in range(depth):
            q = int(rng.integers(0, n_qubits))
            if rng.random() < 0.45:
                q2 = int((q + rng.integers(1, n_qubits)) % n_qubits)
                g2 = str(
                    rng.choice(
                        [
                            "cx",
                            "cy",
                            "cz",
                            "cp",
                            "crx",
                            "cry",
                            "crz",
                            "ch",
                            "iswap",
                            "swap",
                            "rxx",
                            "ryy",
                            "rzz",
                        ]
                    )
                )
                if g2 in {"cx", "cy", "cz", "ch", "iswap", "swap"}:
                    c = getattr(c, g2)(q, q2)
                else:
                    c = getattr(c, g2)(float(rng.uniform(-math.pi, math.pi)), q, q2)
            else:
                g1 = str(rng.choice(["h", "sx", "sxdg", "rx", "ry", "rz", "p", "u"]))
                if g1 == "u":
                    c = c.u(
                        float(rng.uniform(-math.pi, math.pi)),
                        float(rng.uniform(-math.pi, math.pi)),
                        float(rng.uniform(-math.pi, math.pi)),
                        q,
                    )
                elif g1 in {"rx", "ry", "rz", "p"}:
                    c = getattr(c, g1)(float(rng.uniform(-math.pi, math.pi)), q)
                else:
                    c = getattr(c, g1)(q)

        obs = [_random_pauli_string(n_qubits, rng), _random_hamiltonian(n_qubits, rng, n_terms=2)]
        sv_fused = np.asarray(sim.statevector(c, fusion=True), dtype=np.complex128)
        sv_unfused = np.asarray(sim.statevector(c, fusion=False), dtype=np.complex128)
        assert np.allclose(sv_fused, sv_unfused, atol=1e-9)

        exp_dense = np.asarray(sim.expectations(c, obs), dtype=np.float64)
        rho = np.asarray(sim.density_matrix(c), dtype=np.complex128)
        assert np.allclose(rho, np.outer(sv_fused, np.conj(sv_fused)), atol=1e-9)

        mps = sim.MPSBackend(max_bond_dimension=1 << n_qubits)
        exp_mps = np.asarray(mps.readout(c, obs).values, dtype=np.float64)
        assert np.allclose(exp_mps, exp_dense, atol=1e-9)

        hpc = sim.HPCBatchSimulator()
        exp_hpc = np.asarray(hpc.run_batch(c, [{}], observables=obs), dtype=np.float64)[0]
        assert np.allclose(exp_hpc, exp_dense, atol=1e-9)

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_parameterized_batch_simulator_parity(self, seed: int) -> None:
        """Batched parameter bindings parity across dense, density, mps, hpc_batch, and
        pauli_prop.
        """
        rng = np.random.default_rng(1800 + seed)
        n_qubits = (seed % 4) + 1
        c, pnames = _make_random_param_circuit(
            n_qubits, n_params=3, depth=7, rng=rng, allow_controlled=False, allow_nonlinear=True
        )
        obs = [_random_pauli_string(n_qubits, rng), _random_hamiltonian(n_qubits, rng, n_terms=2)]
        bindings_batch = [
            {p: float(rng.uniform(-math.pi, math.pi)) for p in pnames} for _ in range(4)
        ]

        hpc = sim.HPCBatchSimulator()
        exp_hpc = np.asarray(hpc.run_batch(c, bindings_batch, observables=obs), dtype=np.float64)
        mps = sim.MPSBackend(max_bond_dimension=1 << n_qubits)

        for b_idx, bindings in enumerate(bindings_batch):
            exp_dense = np.asarray(sim.expectations(c, obs, bindings), dtype=np.float64)
            sv = np.asarray(sim.statevector(c, bindings), dtype=np.complex128)
            rho = np.asarray(sim.density_matrix(c, bindings), dtype=np.complex128)
            assert np.allclose(rho, np.outer(sv, np.conj(sv)), atol=1e-9)

            exp_mps = np.asarray(mps.readout(c.bind(bindings), obs).values, dtype=np.float64)
            assert np.allclose(exp_mps, exp_dense, atol=1e-9)
            assert np.allclose(exp_hpc[b_idx], exp_dense, atol=1e-9)

            exp_pp = np.array(
                [
                    PauliPropagationPlan(c, o, tau=0.0, w_max=None, max_terms=200000)
                    .run(bindings)
                    .expectation
                    for o in obs
                ],
                dtype=np.float64,
            )
            assert np.allclose(exp_pp, exp_dense, atol=1e-9)


# ===========================================================================
# Differential Suite 2: Compiler & Pass Semantic Equivalence
# ===========================================================================


class TestDifferentialCompilerEquivalence:
    @pytest.mark.parametrize("seed", list(range(30)))
    def test_compiler_passes_full_unitary_equivalence(self, seed: int) -> None:
        """Full unitary & expectation equivalence (atol=1e-8) across all compiler passes & QASM3
        round-trip.
        """
        rng = np.random.default_rng(2000 + seed)
        n_qubits = (seed % 4) + 1  # 1..4 qubits (full 2^n unitary)
        depth = int(rng.integers(6, 15))
        profile = "phase_poly" if seed % 3 == 0 else "rich"
        c = _make_random_circuit(n_qubits, depth, rng, gate_profile=profile)
        U_ref = _circuit_unitary(c)
        obs = [_random_pauli_string(n_qubits, rng), _random_hamiltonian(n_qubits, rng, n_terms=2)]
        exp_ref = np.asarray(sim.expectations(c, obs), dtype=np.float64)

        qasm3_text = interop.convert(c, target="openqasm3").value
        c_qasm3 = interop.convert(qasm3_text, source="openqasm3", target="ir").value

        passes: list[tuple[str, ir.Circuit]] = [
            ("simplify", compiler.simplify(c)),
            ("fuse_pauli_rotations", pauli_fusion.fuse_pauli_rotations(c).circuit),
            ("optimize_zx[full_reduce]", zx_opt.optimize_zx(c, strategy="full_reduce").circuit),
            ("optimize_zx[phase_poly]", zx_opt.optimize_zx(c, strategy="phase_poly").circuit),
            ("phase_folding", phase_folding.fold_block(c, lambda _: None)[0]),
            (
                "transpile_to_basis[ibm]",
                qasm_roundtrip.transpile_to_basis(c, basis=("rz", "sx", "x", "cx")),
            ),
            ("transpile_to_basis[u3]", qasm_roundtrip.transpile_to_basis(c, basis=("u3", "cx"))),
            ("openqasm3_roundtrip", c_qasm3),
        ]

        for pass_name, c_opt in passes:
            U_opt = _circuit_unitary(c_opt)
            u_err = _unitary_error_up_to_global_phase(U_ref, U_opt)
            assert u_err <= 1e-8, f"seed={seed} pass={pass_name}: unitary err={u_err:.3e}"

            exp_opt = np.asarray(sim.expectations(c_opt, obs), dtype=np.float64)
            assert np.allclose(exp_opt, exp_ref, atol=1e-8), (
                f"seed={seed} pass={pass_name}: expectation mismatch {exp_opt} vs {exp_ref}"
            )

    @pytest.mark.parametrize("seed", list(range(20)))
    def test_transpile_multi_basis_and_topology_equivalence(self, seed: int) -> None:
        """Transpiler equivalence (atol=1e-8) across coupling topologies, basis sets, and opt
        levels 0..3.
        """
        rng = np.random.default_rng(2500 + seed)
        n_qubits = (seed % 3) + 2  # 2..4 qubits
        depth = int(rng.integers(6, 13))
        c = _make_random_circuit(n_qubits, depth, rng, gate_profile="rich")
        sv_ref = np.asarray(sim.statevector(c), dtype=np.complex128)

        # Vary topology: linear, ring, star
        if seed % 3 == 0:
            edges = tuple((q, q + 1) for q in range(n_qubits - 1))
        elif seed % 3 == 1 and n_qubits >= 3:
            edges = tuple((q, (q + 1) % n_qubits) for q in range(n_qubits))
        else:
            edges = tuple((0, q) for q in range(1, n_qubits))

        basis_sets = [
            ("ibm_cx", frozenset({"rz", "sx", "x", "cx"})),
            ("ibm_heron", frozenset({"rz", "sx", "x", "cz"})),
            ("google_willow", frozenset({"rx", "ry", "rz", "cz"})),
            ("ionq_forte", frozenset({"rx", "ry", "rz", "rxx"})),
        ]
        opt_level = seed % 4

        for bname, bgates in basis_sets:
            target = oq.BackendTarget(f"topo_{bname}", n_qubits, edges, bgates)
            res = oq.transpile(c, target, optimization_level=opt_level, seed=seed)
            sv_t = np.asarray(sim.statevector(res.circuit), dtype=np.complex128)
            sv_logical = _unpermute_statevector(sv_t, res.final_layout, n_qubits)
            err = _state_error_up_to_global_phase(sv_ref, sv_logical)
            assert err <= 1e-8, (
                f"seed={seed} level={opt_level} basis={bname}: statevector err={err:.3e}"
            )
            for op in res.circuit.operations:
                assert op.name in bgates, f"Gate {op.name} not in target basis {bgates}"

    def test_transpile_u_cx_basis_compliance(self) -> None:
        """Verify transpile() lowers all 1Q gates cleanly for basis={'u', 'cx'}."""
        c = ir.Circuit(2).h(0).cx(0, 1)
        target = oq.BackendTarget("u_cx", 2, ((0, 1),), frozenset({"u", "cx"}))
        res = oq.transpile(c, target, optimization_level=2, seed=0)
        for op in res.circuit.operations:
            assert op.name in target.basis_gates, (
                f"Non-basis gate '{op.name}' leaked into transpiled circuit for basis="
                f"{target.basis_gates}"
            )

    @pytest.mark.parametrize("seed", list(range(15)))
    def test_parameterized_compiler_and_qasm3_roundtrip_equivalence(self, seed: int) -> None:
        """Parameterized circuits survive compiler passes & OpenQASM 3 round-trip with exact
        unitary parity.
        """
        rng = np.random.default_rng(2800 + seed)
        n_qubits = (seed % 3) + 2  # 2..4 qubits
        c, pnames = _make_random_param_circuit(
            n_qubits, n_params=3, depth=8, rng=rng, allow_controlled=True, allow_nonlinear=False
        )
        bindings = {p: float(rng.uniform(-math.pi, math.pi)) for p in pnames}
        U_ref = _circuit_unitary(c, bindings)

        qasm3_text = interop.convert(c, target="openqasm3").value
        c_qasm3 = interop.convert(qasm3_text, source="openqasm3", target="ir").value

        passes = [
            ("simplify", compiler.simplify(c)),
            ("fuse_pauli_rotations", pauli_fusion.fuse_pauli_rotations(c).circuit),
            ("optimize_zx[full_reduce]", zx_opt.optimize_zx(c, strategy="full_reduce").circuit),
            ("phase_folding", phase_folding.fold_block(c, lambda _: None)[0]),
            (
                "transpile_to_basis[ibm]",
                qasm_roundtrip.transpile_to_basis(c, basis=("rz", "sx", "x", "cx")),
            ),
            ("openqasm3_roundtrip", c_qasm3),
        ]
        for pname, c_opt in passes:
            err = _unitary_error_up_to_global_phase(U_ref, _circuit_unitary(c_opt, bindings))
            assert err <= 1e-8, f"seed={seed} pass={pname}: parameterized unitary err={err:.3e}"

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_clifford_t_basis_transpile_and_inverse_identity(self, seed: int) -> None:
        """Clifford+T transpile_to_basis and c.compose(c.inverse()) == I."""
        rng = np.random.default_rng(2950 + seed)
        n_qubits = (seed % 3) + 2
        c = ir.Circuit(n_qubits)
        for _ in range(10):
            q = int(rng.integers(0, n_qubits))
            if rng.random() < 0.35:
                q2 = int((q + rng.integers(1, n_qubits)) % n_qubits)
                c = c.cx(q, q2)
            else:
                g = str(rng.choice(["h", "s", "sdg", "t", "tdg", "x", "y", "z"]))
                c = getattr(c, g)(q)

        U_ref = _circuit_unitary(c)
        c_ct = qasm_roundtrip.transpile_to_basis(c, basis=("h", "s", "t", "cx"))
        assert _unitary_error_up_to_global_phase(U_ref, _circuit_unitary(c_ct)) <= 1e-8

        c_id = c.compose(c.inverse())
        U_id = _circuit_unitary(c_id)
        assert (
            _unitary_error_up_to_global_phase(U_id, np.eye(1 << n_qubits, dtype=np.complex128))
            <= 1e-8
        )


# ===========================================================================
# Differential Suite 3: Autodiff Cross-Method & Cross-Framework Parity
# ===========================================================================


class TestDifferentialAutodiffParity:
    @pytest.mark.parametrize("seed", list(range(25)))
    def test_five_engine_autodiff_parity_random_circuits(self, seed: int) -> None:
        """Exact gradient parity (atol=1e-6) across adjoint, parameter_shift, FD, PyTorch, and
        JAX.
        """
        rng = np.random.default_rng(3000 + seed)
        n_qubits = (seed % 4) + 1  # 1..4 qubits
        n_params = int(rng.integers(2, 5))
        depth = int(rng.integers(6, 12))
        c, pnames = _make_random_param_circuit(
            n_qubits,
            n_params=n_params,
            depth=depth,
            rng=rng,
            allow_controlled=True,
            allow_nonlinear=True,
        )
        observables = [
            _random_pauli_string(n_qubits, rng),
            _random_hamiltonian(n_qubits, rng, n_terms=3),
        ]
        vals = rng.uniform(-math.pi, math.pi, size=len(pnames))
        bindings = {name: float(v) for name, v in zip(pnames, vals, strict=False)}
        cot = rng.uniform(-1.5, 1.5, size=(1, len(observables)))

        # 1. Central finite differences (ground-truth numerical oracle)
        g_fd = _central_finite_diff_vjp(c, observables, bindings, cot[0], pnames, eps=1e-6)

        # 2. Adjoint VJP
        g_adj = np.asarray(
            autodiff.adjoint_vjp(c, observables, [bindings], cot, parameters=pnames),
            dtype=np.float64,
        )[0]
        assert np.allclose(g_adj, g_fd, atol=1e-6), (
            f"seed={seed}: adjoint_vjp vs FD max_err={np.max(np.abs(g_adj - g_fd)):.3e}"
        )

        # 3. Parameter-shift VJP
        g_ps = np.asarray(
            autodiff.parameter_shift_vjp(c, observables, [bindings], cot, parameters=pnames),
            dtype=np.float64,
        )[0]
        assert np.allclose(g_ps, g_fd, atol=1e-6), (
            f"seed={seed}: parameter_shift_vjp vs FD max_err={np.max(np.abs(g_ps - g_fd)):.3e}"
        )
        assert np.allclose(g_adj, g_ps, atol=1e-9), (
            f"seed={seed}: adjoint_vjp vs parameter_shift_vjp max_err="
            f"{np.max(np.abs(g_adj - g_ps)):.3e}"
        )

        # 4. PyTorch autograd (CrossFrameworkQNode)
        qnode = autodiff.CrossFrameworkQNode(c, observables, param_names=pnames)
        t_params = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        t_out = qnode.torch_apply(t_params)
        t_loss = torch.dot(t_out, torch.tensor(cot[0], dtype=torch.float64))
        t_loss.backward()
        g_torch = t_params.grad.detach().cpu().numpy()
        assert np.allclose(g_torch, g_adj, atol=1e-6), (
            f"seed={seed}: PyTorch autograd vs adjoint max_err="
            f"{np.max(np.abs(g_torch - g_adj)):.3e}"
        )

        # 5. JAX jax.grad (CrossFrameworkQNode)
        jax_fn = qnode.as_jax_fn()
        cot_j = jnp.array(cot[0], dtype=jnp.float64)
        g_jax = np.asarray(
            jax.grad(lambda x: jnp.dot(jax_fn(x), cot_j))(jnp.array(vals, dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert np.allclose(g_jax, g_adj, atol=1e-6), (
            f"seed={seed}: JAX jax.grad vs adjoint max_err={np.max(np.abs(g_jax - g_adj)):.3e}"
        )

    @pytest.mark.parametrize("seed", list(range(12)))
    def test_autodiff_jvp_jacobian_and_hpc_vjp_parity(self, seed: int) -> None:
        """Parity across adjoint_vjp, adjoint_jvp, parameter_shift_jacobian, HPCBatch vjp_batch,
        and PauliProp QNode.
        """
        rng = np.random.default_rng(3500 + seed)
        n_qubits = (seed % 3) + 2
        c, pnames = _make_random_param_circuit(
            n_qubits, n_params=3, depth=7, rng=rng, allow_controlled=False, allow_nonlinear=True
        )
        observables = [
            _random_pauli_string(n_qubits, rng),
            _random_hamiltonian(n_qubits, rng, n_terms=2),
        ]
        batch_size = 3
        bindings_batch = [
            {p: float(rng.uniform(-math.pi, math.pi)) for p in pnames} for _ in range(batch_size)
        ]
        cot_batch = rng.uniform(-1.5, 1.5, size=(batch_size, len(observables)))
        tan_batch = rng.uniform(-1.0, 1.0, size=(batch_size, len(pnames)))

        g_adj = np.asarray(
            autodiff.adjoint_vjp(c, observables, bindings_batch, cot_batch, parameters=pnames),
            dtype=np.float64,
        )
        jvp_adj = np.asarray(
            autodiff.adjoint_jvp(c, observables, bindings_batch, tan_batch, parameters=pnames),
            dtype=np.float64,
        )
        jac_ps = np.asarray(
            autodiff.parameter_shift_jacobian(c, observables, bindings_batch, parameters=pnames),
            dtype=np.float64,
        )
        # VJP/JVP duality check: <cot, J @ tan> == <J^T @ cot, tan>
        lhs = np.einsum("bo,bo->b", cot_batch, jvp_adj)
        rhs = np.einsum("bp,bp->b", g_adj, tan_batch)
        assert np.allclose(lhs, rhs, atol=1e-9)

        # Jacobian vs VJP & JVP
        g_from_jac = np.einsum("bo,bop->bp", cot_batch, jac_ps)
        jvp_from_jac = np.einsum("bop,bp->bo", jac_ps, tan_batch)
        assert np.allclose(g_from_jac, g_adj, atol=1e-6)
        assert np.allclose(jvp_from_jac, jvp_adj, atol=1e-6)

        # HPCBatchSimulator.vjp_batch
        hpc = sim.HPCBatchSimulator()
        g_hpc = np.asarray(
            hpc.vjp_batch(c, bindings_batch, observables, cot_batch, parameters=pnames),
            dtype=np.float64,
        )
        assert np.allclose(g_hpc, g_adj, atol=1e-6)

        # CrossFrameworkQNode with backend="pauli_prop" & diff_method="parameter_shift"
        qn_pp = autodiff.CrossFrameworkQNode(
            c,
            observables,
            param_names=pnames,
            backend="pauli_prop",
            diff_method="parameter_shift",
            backend_kwargs={"tau": 0.0, "w_max": None},
        )
        x0 = np.array([bindings_batch[0][p] for p in pnames], dtype=np.float64)
        jfn_pp = qn_pp.as_jax_fn()
        g_pp_jax = np.asarray(
            jax.grad(lambda x: jnp.dot(jfn_pp(x), jnp.array(cot_batch[0], dtype=jnp.float64)))(
                jnp.array(x0, dtype=jnp.float64)
            ),
            dtype=np.float64,
        )
        assert np.allclose(g_pp_jax, g_adj[0], atol=1e-6)

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_torch_and_jax_quantum_layer_parity(self, seed: int) -> None:
        """Forward + input/weight gradient parity across torch.QuantumLayer, jax.QuantumLayer, and
        adjoint_vjp.
        """
        rng = np.random.default_rng(3800 + seed)
        n_qubits = (seed % 3) + 2
        c, pnames = _make_random_param_circuit(
            n_qubits, n_params=4, depth=7, rng=rng, allow_controlled=True, allow_nonlinear=False
        )
        in_params = pnames[:2]
        w_params = pnames[2:]
        observables = [
            _random_pauli_string(n_qubits, rng),
            _random_hamiltonian(n_qubits, rng, n_terms=2),
        ]

        batch_size = 3
        x_np = rng.uniform(-math.pi, math.pi, size=(batch_size, len(in_params)))
        w_np = rng.uniform(-math.pi, math.pi, size=(len(w_params),))
        cot_np = rng.uniform(-1.0, 1.0, size=(batch_size, len(observables)))

        # PyTorch QuantumLayer
        t_layer = oq_torch.QuantumLayer(
            c, in_params, w_params, observables=observables, dtype=torch.float64
        )
        with torch.no_grad():
            t_layer.weights.copy_(torch.tensor(w_np, dtype=torch.float64))
        tx = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        ty = t_layer(tx)
        torch.sum(ty * torch.tensor(cot_np, dtype=torch.float64)).backward()
        t_out = ty.detach().numpy()
        t_dx = tx.grad.detach().numpy()
        t_dw = t_layer.weights.grad.detach().numpy()

        # JAX QuantumLayer
        j_layer = oq_jax.QuantumLayer(c, in_params, w_params, observables=observables)
        jw = jnp.array(w_np, dtype=jnp.float64)
        jx = jnp.array(x_np, dtype=jnp.float64)
        jcot = jnp.array(cot_np, dtype=jnp.float64)
        j_out = np.asarray(j_layer(jw, jx), dtype=np.float64)
        j_dw, j_dx = jax.grad(lambda w, x: jnp.sum(j_layer(w, x) * jcot), argnums=(0, 1))(jw, jx)
        j_dw = np.asarray(j_dw, dtype=np.float64)
        j_dx = np.asarray(j_dx, dtype=np.float64)

        # Reference adjoint_vjp
        bindings_batch = [
            {
                **{p: float(x_np[b, k]) for k, p in enumerate(in_params)},
                **{p: float(w_np[k]) for k, p in enumerate(w_params)},
            }
            for b in range(batch_size)
        ]
        all_p = in_params + w_params
        g_ref = np.asarray(
            autodiff.adjoint_vjp(c, observables, bindings_batch, cot_np, parameters=all_p),
            dtype=np.float64,
        )
        ref_dx = g_ref[:, : len(in_params)]
        ref_dw = np.sum(g_ref[:, len(in_params) :], axis=0)

        assert np.allclose(t_out, j_out, atol=1e-9)
        assert np.allclose(t_dx, ref_dx, atol=1e-6)
        assert np.allclose(j_dx, ref_dx, atol=1e-6)
        assert np.allclose(t_dw, ref_dw, atol=1e-6)
        assert np.allclose(j_dw, ref_dw, atol=1e-6)


# ===========================================================================
# Differential Suite 4: Quant Finance Cross-Solver Consistency
# ===========================================================================


def _make_random_finance_dataset(
    seed: int, regime: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (returns, expected_returns, cov) for PD, ill-conditioned, near-singular, or
    zero-var regimes.
    """
    rng = np.random.default_rng(4000 + seed)
    n_assets = int(rng.integers(3, 8))
    n_periods = int(rng.integers(45, 95))
    mu = rng.normal(0.002, 0.01, size=n_assets)

    if regime == "pd":
        A = rng.normal(0.0, 0.02, size=(n_assets, n_assets))
        cov = A @ A.T + 1e-4 * np.eye(n_assets)
    elif regime == "ill_conditioned":
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n_assets, n_assets)))
        eigs = np.geomspace(1e-2, 1e-8, num=n_assets)
        cov = Q @ np.diag(eigs) @ Q.T
    elif regime == "near_singular":
        rank = max(1, min(2, n_assets - 1))
        A = rng.normal(0.0, 0.025, size=(n_assets, rank))
        cov = A @ A.T + 1e-10 * np.eye(n_assets)
    else:  # zero_variance asset
        A = rng.normal(0.0, 0.02, size=(n_assets, n_assets))
        cov = A @ A.T + 1e-4 * np.eye(n_assets)
        cov[0, :] = 0.0
        cov[:, 0] = 0.0

    cov = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(n_assets))
    returns = rng.normal(0.0, 1.0, size=(n_periods, n_assets)) @ L.T + mu
    if regime == "zero_variance":
        returns[:, 0] = mu[0]
    return returns, mu, cov
