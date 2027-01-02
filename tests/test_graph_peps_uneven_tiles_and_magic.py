import itertools
import math
import unittest

import numpy as np

from openqml import Circuit, Parameter, PauliString, PEPSState
from openqml.autodiff.adjoint import adjoint_vjp
from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import audit_quantum_magic, estimate_m2_mps
from openqml.sim.dense import expectation, statevector
from openqml.sim.multi_node import MultiNodeStateSimulator, NodeTopologyConfig
from openqml.sim.tensor_train import TensorTrainState, tt_from_dense


class GraphPEPSTests(unittest.TestCase):
    def test_lattice_and_long_range_against_dense(self):
        state = PEPSState.rectangular(2, 3, [1, 0], max_memory_mb=64)
        c = (
            Circuit(6)
            .h(0)
            .cx(0, 1)
            .cx(0, 3)
            .ry(0.2, 4)
            .cx(5, 1)
            .rzz(0.35, 2, 4)
            .rx(0.15, 3)
            .with_global_phase(0.37)
        )
        evolved = state.evolve(c)
        self.assertIn((1, 5), evolved.edges)
        self.assertIn((2, 4), evolved.edges)
        self.assertEqual(len(state.edges), 7)
        amplitudes = [evolved.amplitude(bits) for bits in itertools.product((0, 1), repeat=6)]
        np.testing.assert_allclose(amplitudes, statevector(c), atol=2e-12)
        self.assertAlmostEqual(evolved.norm_squared(), 1)
        for word in ("XXXXXX", "ZZIIII", "IIYIZI", "ZIXYYX"):
            self.assertAlmostEqual(evolved.expectation(word), expectation(c, word), places=11)

    def test_heterogeneous_and_nonedge_reversed_gate(self):
        rng = np.random.default_rng(199)
        a, b = np.array([1, 2j]), np.array([1, 2, 3j])
        psi = np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b))
        gate, _ = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
        state = PEPSState.product([a, b], [])
        evolved = state.apply_gate((1, 0), gate)
        actual = np.array([evolved.amplitude(p) for p in itertools.product(range(2), range(3))])
        expected = (gate @ psi.reshape(2, 3).T.reshape(-1)).reshape(3, 2).T.reshape(-1)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        op = np.diag([1, 0, -1])
        self.assertAlmostEqual(
            evolved.expectation_product({1: op}).real,
            np.vdot(expected, np.kron(np.eye(2), op) @ expected).real,
        )

    def test_large_grid_and_local_split_error(self):
        # No exponential statevector is constructed even though the graph contains cycles.
        state = PEPSState.rectangular(5, 13, [1, 0], max_memory_mb=16)
        state = state.evolve(Circuit(65).h(0).cx(0, 64))
        self.assertAlmostEqual(state.expectation("Z" + "I" * 63 + "Z"), 1)
        self.assertAlmostEqual(abs(state.amplitude([0] * 65)), 1 / np.sqrt(2))
        bell = PEPSState.rectangular(1, 2, [1, 0])
        bell = bell.evolve(Circuit(2).h(0).cx(0, 1), max_bond_dim=1)
        self.assertAlmostEqual(bell.local_discarded_squared_norm, 0.5)

    def test_budget_and_invalid_bonds(self):
        with self.assertRaises(ResourceError):
            PEPSState.rectangular(100, 100, [1, 0], max_memory_mb=0.1)
        with self.assertRaises(ValidationError):
            PEPSState.product([[1, 0]], [(0, 0)])
        with self.assertRaises(ValidationError):
            PEPSState([np.zeros((2, 2)), np.zeros((2, 3))], [(0, 1)])
        with self.assertRaises(ValidationError):
            PEPSState.rectangular(2, 2, [1, 0]).evolve(Circuit(4).ccx(0, 1, 2))


class MagicSamplingTests(unittest.TestCase):
    def test_small_exact_and_seeded_interval(self):
        state = tt_from_dense(np.array([1, np.exp(1j * np.pi / 4)]))
        estimate = estimate_m2_mps(state, shots=10000, seed=5, max_memory_mb=8)
        exact = audit_quantum_magic(state).m2_sre
        self.assertLessEqual(estimate.m2_lower, exact)
        self.assertGreaterEqual(estimate.m2_upper, exact)
        self.assertAlmostEqual(estimate.m2_sre, exact, places=2)
        self.assertEqual(estimate, estimate_m2_mps(state, shots=10000, seed=5, max_memory_mb=8))

    def test_high_bond_under_explicit_budget(self):
        rng = np.random.default_rng(81)
        v = rng.normal(size=64) + 1j * rng.normal(size=64)
        v /= np.linalg.norm(v)
        state = tt_from_dense(v)
        self.assertEqual(state.max_bond_dim, 8)
        with self.assertRaises(ResourceError):
            audit_quantum_magic(state, max_memory_mb=16)
        r = estimate_m2_mps(state, shots=4000, seed=13, max_memory_mb=16)
        reference = audit_quantum_magic(v).m2_sre
        self.assertLessEqual(r.m2_lower, reference)
        self.assertGreaterEqual(r.m2_upper, reference)
        self.assertTrue(math.isfinite(r.m2_sre))

    def test_wide_stabilizer_and_validation(self):
        state = TensorTrainState([np.array([[[1], [0]]], complex)] * 129)
        r = estimate_m2_mps(state, shots=64, seed=3, max_memory_mb=1)
        self.assertAlmostEqual(r.m2_sre, 0, places=10)
        with self.assertRaises(ResourceError):
            estimate_m2_mps(state, shots=1, max_memory_mb=0.001)
        with self.assertRaises(ValidationError):
            estimate_m2_mps(state, shots=0)


class UnevenTileTests(unittest.TestCase):
    def test_nonbinary_layout_all_local_interfaces(self):
        circuit = Circuit(5).h(0).cx(0, 4).ry(0.7, 2).cx(2, 3)
        reference = statevector(circuit)
        for layout in (
            NodeTopologyConfig(rank_nodes=(0, 0, 1)),
            NodeTopologyConfig(rank_nodes=(0, 1, 1), rank_tiles=(1, 2, 5)),
            NodeTopologyConfig(rank_nodes=(0, 1, 0, 1, 2)),
        ):
            with self.subTest(layout=layout):
                simulator = MultiNodeStateSimulator(layout)
                shards, report, order = simulator.run_shards(circuit)
                np.testing.assert_allclose(np.concatenate(shards), reference, atol=1e-12)
                self.assertEqual(len(shards), layout.total_ranks)
                self.assertEqual(report.rank_state_bytes, tuple(s.nbytes for s in shards))
                self.assertEqual(order, list(range(5)))
                words = ["XIIIX", "ZIIIZ", "IIYII"]
                np.testing.assert_allclose(
                    simulator.expectations(circuit, words),
                    [expectation(circuit, word) for word in words],
                    atol=1e-12,
                )
                self.assertAlmostEqual(
                    simulator.compute_entanglement_entropy(circuit, [0]), math.log(2)
                )
                self.assertAlmostEqual(simulator.fidelity_distributed(circuit, circuit), 1)
                self.assertEqual(
                    sum(simulator.measure_shots_distributed(circuit, shots=13).values()), 13
                )
                evolved, result = simulator.evolve_trotter_distributed(
                    [(1, "XIIII")], 0.3, 2, initial_circuit=circuit
                )
                np.testing.assert_allclose(evolved, statevector(circuit.rx(0.6, 0)), atol=1e-12)
                self.assertEqual(result.total_ranks, layout.total_ranks)

    def test_no_network_charge_within_owner(self):
        topology = NodeTopologyConfig(
            rank_nodes=(0, 1, 1), rank_tiles=(2, 1, 1), enable_swap_coalescing=False
        )
        sim = MultiNodeStateSimulator(topology)
        stats = sim.simulate(Circuit(2).h(1)).exchange_stats
        self.assertEqual(stats.intra_node_bytes, 2 * 16)
        self.assertEqual(stats.inter_node_bytes, 0)
        stats = sim.simulate(Circuit(2).h(0)).exchange_stats
        self.assertEqual(stats.intra_node_bytes, 0)
        self.assertEqual(stats.inter_node_bytes, 4 * 16)

    def test_adjoint_and_memory_admission(self):
        p = Parameter("a")
        c = Circuit(4).ry(p, 0).cx(0, 3)
        topology = NodeTopologyConfig(rank_nodes=(0, 1, 1))
        sim = MultiNodeStateSimulator(topology)
        bindings = {"a": 0.3}
        obs, cot = [PauliString("ZIII"), PauliString("XIIX")], [[0.5, 0.8]]
        result = sim.adjoint_vjp_distributed(c, obs, bindings, cot)
        reference = adjoint_vjp(c, obs, bindings, cot)
        np.testing.assert_allclose(result, reference, atol=1e-12)
        with self.assertRaises(ResourceError):
            MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=3, max_memory_mb=0.001)).statevector(
                Circuit(10)
            )


if __name__ == "__main__":
    unittest.main()
