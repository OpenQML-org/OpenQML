import itertools
import math
import unittest

import numpy as np

from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import (
    DephasingCovarianceReport,
    LPDOState,
    NativeQuantumAIConfig,
    NativeQuantumStateAI,
    QuantumChannelProgram,
    QuantumChannelStep,
    compute_sld_qfim_and_uhlmann,
    momentum_qfi_from_local_qfim,
    momentum_qfi_spectrum,
)
from openqml.sim.tensor_train import TensorTrainState, tt_from_dense


def _embedded(operators):
    n = len(operators)
    result = []
    for j in range(n):
        op = np.ones((1, 1))
        for i, generator in enumerate(operators):
            op = np.kron(op, generator if i == j else np.eye(len(generator)))
        result.append(op)
    return np.array(result)


def _ghz(n):
    first = np.eye(2).reshape(1, 2, 2) / np.sqrt(2)
    middle = np.zeros((2, 2, 2))
    middle[0, 0, 0] = middle[1, 1, 1] = 1
    last = np.eye(2).reshape(2, 2, 1)
    return TensorTrainState([first, *[middle] * (n - 2), last])


class MomentumQFITests(unittest.TestCase):
    def test_pure_and_mixed_sld_against_dense(self):
        rng = np.random.default_rng(18)
        n = 5
        vec = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        vec /= np.linalg.norm(vec)
        ops = rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))
        ops += ops.conj().transpose(0, 2, 1).copy()
        embedded = _embedded(ops)
        eig = np.linalg.eigvalsh(ops)
        width = float(np.max(eig[:, -1] - eig[:, 0]))
        result = momentum_qfi_spectrum(tt_from_dense(vec, cutoff=0), ops)
        reference = []
        for m in range(n):
            phases = np.exp(-2j * np.pi * m * np.arange(n) / n)
            aq = np.einsum("j,jab->ab", phases, embedded)
            v = aq @ vec
            reference.append(4 * np.linalg.norm(v - np.vdot(vec, v) * vec) ** 2 / n)
        np.testing.assert_allclose(result.qfi_density, reference, rtol=1e-12, atol=1e-12)
        for mix in (0.0, 0.45, 1.0):
            rho = (1 - mix) * np.outer(vec, vec.conj()) + mix * np.eye(len(vec)) / len(vec)
            drho = -1j * (embedded @ rho - rho @ embedded)
            geometry = compute_sld_qfim_and_uhlmann(rho, drho)
            spectrum = geometry.local_momentum_spectrum(spectral_width=width)
            direct = []
            for m in range(n):
                phases = np.exp(-2j * np.pi * m * np.arange(n) / n)
                direct.append((phases.conj() @ geometry.qfim @ phases).real / n)
            np.testing.assert_allclose(spectrum.qfi_density, direct, atol=1e-12)
            if mix == 0:
                np.testing.assert_allclose(spectrum.qfi_density, reference, atol=1e-10)
            if mix == 1:
                np.testing.assert_array_equal(spectrum.qfi_density, np.zeros(n))

    def test_bell_nonzero_momentum_and_bound(self):
        state = tt_from_dense(np.array([0.0, 1.0, 1.0, 0.0]))
        r = momentum_qfi_spectrum(state, np.diag([1.0, -1.0]))
        np.testing.assert_allclose(r.qfi_density, [0, 8], atol=1e-12)
        bound = r.k_producible_bound(1)
        self.assertEqual(bound.modes, (1,))
        self.assertAlmostEqual(bound.infidelity_lower, (math.sqrt(2) - 1) ** 2 / 8)
        self.assertGreaterEqual(bound.fidelity_upper, 0.5)  # exact Bell/product maximum
        self.assertEqual(r.k_producible_bound(2).fidelity_upper, 1.0)
        self.assertFalse(r.normalized_qfi_density.flags.writeable)

    def test_k_producible_mixture_and_subset_optimization(self):
        n = 4
        pair = np.array([1, 0, 0, 1]) / np.sqrt(2)
        v = np.kron(pair, pair)
        z = np.diag([1, -1])
        r = momentum_qfi_spectrum(tt_from_dense(v), z)
        self.assertLessEqual(np.max(r.normalized_qfi_density), 2 + 1e-12)
        self.assertAlmostEqual(r.k_producible_bound(2).fidelity_upper, 1.0)
        rho = 0.6 * np.outer(v, v) + 0.4 * np.diag([1] + [0] * 15)
        ops = _embedded([z] * n)
        sld = compute_sld_qfim_and_uhlmann(rho, -1j * (ops @ rho - rho @ ops))
        r = sld.local_momentum_spectrum(spectral_width=2)
        self.assertAlmostEqual(r.k_producible_bound(2).fidelity_upper, 1.0)
        f = momentum_qfi_spectrum(_ghz(8), z)
        for k in (1, 2, 4):
            reference = 0.0
            for m in range(1, len(f.modes) + 1):
                for subset in itertools.combinations(f.normalized_qfi_density, m):
                    mean = float(np.mean(subset))
                    gap = max(math.sqrt(mean) - math.sqrt(k), 0)
                    reference = max(reference, m * gap**2 / (4 * f.n_sites))
            self.assertAlmostEqual(f.k_producible_bound(k).infidelity_lower, reference)

    def test_no_dense_expansion_and_large_low_bond(self):
        n = 1025
        r = momentum_qfi_spectrum(
            _ghz(n), np.diag([1.0, -1.0]), modes=(0, 1, n - 1), max_memory_mb=8
        )
        np.testing.assert_allclose(r.normalized_qfi_density, [n, 0, 0], atol=1e-9)
        self.assertGreater(r.k_producible_bound(1).infidelity_lower, 0.2)

    def test_one_site_heterogeneous_and_scale(self):
        pair = TensorTrainState(
            [np.array([1, 1]).reshape(1, 2, 1), np.array([1, 1, 1]).reshape(1, 3, 1)]
        )
        ops = [np.diag([1, -1]), np.diag([1, 0, -1])]
        r = momentum_qfi_spectrum(pair, ops)
        np.testing.assert_allclose(r.qfi_density, [10 / 3, 10 / 3], atol=1e-12)
        self.assertAlmostEqual(r.k_producible_bound(1).fidelity_upper, 1)
        for factor in (1e-100, 1e100):
            r2 = momentum_qfi_spectrum(pair, [factor * a for a in ops])
            np.testing.assert_allclose(r2.normalized_qfi_density, r.normalized_qfi_density)
        one = tt_from_dense(np.array([1, 1]))
        self.assertAlmostEqual(momentum_qfi_spectrum(one, ops[0]).qfi_density[0], 4)
        zero = momentum_qfi_spectrum(one, np.eye(2))
        self.assertEqual(zero.spectral_width, 0)
        self.assertEqual(zero.qfi_density[0], 0)

    def test_trained_quantum_weight_uses_shared_mps(self):
        model = NativeQuantumStateAI(NativeQuantumAIConfig(65, 1, 1, max_bond_dim=4))
        model.fit(
            ["sun", "moon"],
            ["a", "b"],
            epochs=1,
            learning_rate=0.1,
            repulsion_scale=0.1,
            lr_decay=1.0,
            seed=3,
        )
        for weight in model.weight_states:
            copies = [site.copy() for site in weight.sites]
            generators = np.diag([1, -1])
            spectrum = weight.momentum_qfi_spectrum(generators, modes=(0, 2))
            reference = momentum_qfi_spectrum(weight.to_mps(), generators, modes=(0, 2))
            np.testing.assert_allclose(spectrum.qfi_density, reference.qfi_density)
            for before, after in zip(copies, weight.sites, strict=True):
                np.testing.assert_array_equal(before, after)

    def test_validation_and_budget(self):
        state = _ghz(3)
        z = np.diag([1, -1])
        for modes in ((), (0, 0), (3,), (-1,), (True,)):
            with self.assertRaises(ValidationError):
                momentum_qfi_spectrum(state, z, modes=modes)
        with self.assertRaises(ValidationError):
            momentum_qfi_spectrum(state, np.array([[0, 1], [0, 0]]))
        with self.assertRaises(ValidationError):
            momentum_qfi_spectrum(LPDOState.from_mps(state), z)
        with self.assertRaises(ResourceError):
            momentum_qfi_spectrum(state, z, max_memory_mb=0.0001)
        with self.assertRaises(ValidationError):
            momentum_qfi_from_local_qfim(np.array([[1, 0.9], [0.9, 0]]), spectral_width=1)
        with self.assertRaises(ValidationError):
            momentum_qfi_from_local_qfim(np.eye(2), spectral_width=0.5)
        with self.assertRaises(ResourceError):
            momentum_qfi_from_local_qfim(np.eye(8), spectral_width=1, max_memory_mb=0.0001)
        with self.assertRaises(ValidationError):
            momentum_qfi_spectrum(TensorTrainState([np.zeros((1, 2, 1))]), np.eye(2))


class DephasingCovarianceTests(unittest.TestCase):
    def test_hadamard_phase_and_dephasing(self):
        h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        p = QuantumChannelProgram(
            {"data": 2},
            [
                QuantumChannelStep(("data",), {"data": 2}, [np.diag([1, 1j])]),
                QuantumChannelStep(("data",), {"data": 2}, [h]),
                QuantumChannelStep(("data",), {"data": 2}, [h]),
                QuantumChannelStep(("data",), {"data": 2}, [np.diag([1, 0]), np.diag([0, 1])]),
            ],
        )
        a, b, c, d = p.audit_dephasing_covariance()
        self.assertIsInstance(a, DephasingCovarianceReport)
        self.assertTrue(a.is_covariant)
        self.assertFalse(b.is_covariant)
        self.assertFalse(c.is_covariant)
        self.assertTrue(d.is_covariant)
        self.assertAlmostEqual(b.coherence_to_population, 1)
        self.assertAlmostEqual(b.population_to_coherence, 1)
        self.assertAlmostEqual(b.residual, math.sqrt(2))
        # The two Hadamard stages cancel, so the whole process is covariant.
        np.testing.assert_allclose(p.evolve(np.array([[0.5, 0.2], [0.2, 0.5]])), np.eye(2) / 2)
        with self.assertRaises(ResourceError):
            p.audit_dephasing_covariance(max_memory_mb=0.0001)

    def test_rectangular_kraus_against_explicit_superoperator(self):
        rng = np.random.default_rng(72)
        rank, dout, din = 4, 3, 5
        a = rng.normal(size=(rank * dout, din)) + 1j * rng.normal(size=(rank * dout, din))
        q, _ = np.linalg.qr(a)
        kraus = q.reshape(rank, dout, din)
        p = QuantumChannelProgram({"x": din}, [QuantumChannelStep(("x",), {"y": dout}, kraus)])
        (report,) = p.audit_dephasing_covariance()
        superop = np.einsum("kai,kbj->abij", kraus, kraus.conj())
        input_diagonal = np.eye(din, dtype=bool)
        output_diagonal = np.eye(dout, dtype=bool)
        incoming = superop * output_diagonal[:, :, None, None] * (~input_diagonal)
        outgoing = superop * (~output_diagonal)[:, :, None, None] * input_diagonal
        self.assertAlmostEqual(report.coherence_to_population, np.linalg.norm(incoming))
        self.assertAlmostEqual(report.population_to_coherence, np.linalg.norm(outgoing))

    def test_preparation_discard_and_wide_named_register(self):
        plus = np.ones((2, 1)) / np.sqrt(2)
        p = QuantumChannelProgram(
            {f"q{i}": 2 for i in range(130)},
            [
                QuantumChannelStep((), {"aux": 2}, [plus]),
                QuantumChannelStep(("aux",), {}, np.eye(2).reshape(2, 1, 2)),
            ],
        )
        a, b = p.audit_dephasing_covariance(max_memory_mb=1)
        self.assertEqual(a.coherence_to_population, 0)
        self.assertAlmostEqual(a.population_to_coherence, 1 / np.sqrt(2))
        self.assertTrue(b.is_covariant)
        self.assertEqual(a.outputs, ("aux",))
        self.assertEqual(b.inputs, ("aux",))
        self.assertEqual(p.input_dim, 2**130)


if __name__ == "__main__":
    unittest.main()
