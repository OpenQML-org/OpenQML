import unittest

import numpy as np

from openqml import Circuit, Parameter, QuantumJumpLearner, QuantumJumpReport
from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import LPDOState, NativeQuantumAIConfig, NativeQuantumStateAI
from openqml.sim.density import density_matrix


class QuantumJumpLearningTests(unittest.TestCase):
    def test_unconditional_dilation_and_wire_order(self):
        width = 3
        learner = QuantumJumpLearner(width, (2, 0), jump_probability=0.37)
        records = [
            (Circuit(width).h(0).cx(0, 2).ry(0.7, 1), 3),
            (Circuit(width).rxx(0.4, 2, 1).rx(-0.3, 0), 1),
            (Circuit(width).rz(0.8, 2).cy(1, 0), 0),
        ]
        exported = Circuit(width + 1)
        for encoder, label in records:
            step = learner.update_circuit(encoder, label)
            self.assertFalse(any(op.name == "measure" for op in step.operations))
            self.assertEqual(step.num_qubits, width + 1)
            exported = exported.extend(step.operations)
            report = learner.train_step(encoder, label)
            self.assertIsInstance(report, QuantumJumpReport)
            exact = density_matrix(exported, backend="numpy").reshape(8, 2, 8, 2)
            expected = np.trace(exact, axis1=1, axis2=3)
            weight = learner.weight_state
            np.testing.assert_allclose(
                weight.reduced_density_matrix(range(width)), expected, atol=1e-11
            )
            self.assertAlmostEqual(weight.trace(), 1.0, places=11)
        self.assertEqual(learner.report().updates, len(records))
        identity = Circuit(width)
        probabilities = learner.predict_proba(identity)
        np.testing.assert_allclose(
            probabilities,
            np.diag(learner.weight_state.reduced_density_matrix((2, 0))).real,
            atol=1e-12,
        )
        for y, probability in enumerate(probabilities):
            self.assertAlmostEqual(learner.probability(identity, y), probability, places=12)
        before = learner.weight_state.reduced_density_matrix(range(width))
        learner.predict(records[0][0])
        learner.sample(records[0][0], seed=1)
        np.testing.assert_array_equal(
            before, learner.weight_state.reduced_density_matrix(range(width))
        )

    def test_analytic_repeated_reset_and_endpoints(self):
        x = Circuit(1)
        model = QuantumJumpLearner(1, (0,), jump_probability=0.25)
        for t in range(1, 9):
            model.train_step(x, 1)
            self.assertAlmostEqual(model.probability(x, 0), 0.75**t, places=12)
        model = QuantumJumpLearner(1, (0,), jump_probability=0)
        model.fit((x, 1) for _ in range(3))
        self.assertEqual(model.predict(x), 0)
        model = QuantumJumpLearner(1, (0,), jump_probability=1)
        model.fit([(x, 1)])
        self.assertEqual(model.sample(x, seed=12), 1)
        model.fit([(x, 0)])
        self.assertEqual(model.sample(x, seed=12), 0)

    def test_mixed_initialization_and_resume(self):
        width = 129
        identity = Circuit(width)
        initial = LPDOState.maximally_mixed(width, max_memory_mb=16)
        np.testing.assert_allclose(initial.marginal_probabilities((128, 0)), [0.25] * 4)
        first = QuantumJumpLearner(
            width, (128,), jump_probability=0.5, initial_state=initial, max_memory_mb=16
        )
        first.train_step(identity, 1)
        checkpoint = first.weight_state
        resumed = QuantumJumpLearner(
            width, (128,), jump_probability=0.5, initial_state=checkpoint, max_memory_mb=16
        )
        resumed.train_step(identity, 1)
        self.assertAlmostEqual(resumed.probability(identity, 1), 0.875)
        self.assertAlmostEqual(first.probability(identity, 1), 0.75)
        self.assertAlmostEqual(initial.marginal_probability((128,), (1,)), 0.5)
        with self.assertRaises(ValidationError):
            LPDOState.maximally_mixed(width, kappa_max=1)

    def test_streamed_text_with_existing_encoder(self):
        encoder = NativeQuantumStateAI(NativeQuantumAIConfig(5, 1, 1))
        learner = QuantumJumpLearner(5, (4,), jump_probability=0.4, encoder=encoder.to_circuit)
        report = learner.fit(iter([("alpha", 0), ("beta", 1), ("alpha", 0)]))
        self.assertEqual(report.updates, 3)
        self.assertAlmostEqual(float(learner.predict_proba("alpha").sum()), 1.0)

    def test_wide_cross_word_local_learning(self):
        for width in (65, 129, 257):
            with self.subTest(width=width):
                circuit = Circuit(width).h(0).cx(0, width - 1)
                learner = QuantumJumpLearner(
                    width, (width - 1,), jump_probability=0.5, max_memory_mb=16
                )
                learner.train_step(circuit, 1)
                self.assertAlmostEqual(learner.probability(circuit, 1), 0.75, places=10)
                self.assertAlmostEqual(learner.weight_state.trace(), 1.0, places=10)

    def test_one_shot_wide_label_register(self):
        width = 70
        wires = tuple(reversed(range(width)))
        identity = Circuit(width)
        learner = QuantumJumpLearner(width, wires, jump_probability=1, max_memory_mb=4)
        target = (1 << 69) | (1 << 27) | 1
        learner.train_step(identity, target)
        self.assertEqual(learner.sample(identity, seed=3), target)
        self.assertAlmostEqual(learner.probability(identity, target), 1.0)
        with self.assertRaises(ResourceError):
            learner.predict_proba(identity)

    def test_joint_born_sampler_preserves_correlation(self):
        state = LPDOState(3)
        state.apply_unitary((0,), np.array([[1, 1], [1, -1]]) / np.sqrt(2))
        cx = np.eye(4)
        cx[[2, 3]] = cx[[3, 2]]
        state.apply_unitary((0, 2), cx)
        np.testing.assert_allclose(state.marginal_probabilities((2, 0)), [0.5, 0, 0, 0.5])
        rng = np.random.default_rng(33)
        draws = [state.sample_marginal((2, 0), rng=rng) for _ in range(100)]
        self.assertEqual(set(draws), {(0, 0), (1, 1)})
        self.assertAlmostEqual(state.trace(), 1.0)

    def test_invalid_and_failed_updates_do_not_commit(self):
        model = QuantumJumpLearner(2, (1,), jump_probability=0.4)
        for circuit, label in [
            (Circuit(3), 0),
            (Circuit(2).reset(0), 0),
            (Circuit(2).rx(Parameter("theta"), 1), 0),
            (Circuit(2), 2),
        ]:
            with self.assertRaises(ValidationError):
                model.train_step(circuit, label)
        self.assertEqual(model.report().updates, 0)
        capped = QuantumJumpLearner(
            2, (1,), jump_probability=0.4, chi_max=1, max_discarded_weight=0
        )
        original = capped.weight_state.reduced_density_matrix((0, 1))
        with self.assertRaises(ResourceError):
            capped.train_step(Circuit(2).h(0).cx(0, 1), 1)
        self.assertEqual(capped.report().updates, 0)
        np.testing.assert_array_equal(capped.weight_state.reduced_density_matrix((0, 1)), original)


if __name__ == "__main__":
    unittest.main()
