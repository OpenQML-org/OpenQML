import math
import unittest
from ctypes import c_int32, c_size_t
from types import SimpleNamespace

import numpy as np

from openqml.errors import BackendError, ValidationError
from openqml.interop.semantics import prove_equivalence
from openqml.ir import Circuit, Operation, PauliString
from openqml.ir.observables import SparseHamiltonian, SparsePauliString
from openqml.qml.ebm import QuantumBoltzmannMachine
from openqml.quantumai import SLDGeometryResult
from openqml.sim import _rust, estimate_thermal_partition
from openqml.sim.pauli_prop import PauliPropagationPlan


class ThermalTests(unittest.TestCase):
    def test_inactive_wires_and_noncommuting_terms(self):
        width = 1000
        hamiltonian = SparseHamiltonian(
            (
                SparsePauliString(width, [(999, "Y")], 0.7),
                SparsePauliString(width, [(1, "Z")], 0.6),
                SparsePauliString(width, [(999, "X"), (1, "Z")], -0.3),
                SparsePauliString(width, [], 0.2),
            )
        )
        x = np.array([[0, 1], [1, 0]])
        y = np.array([[0, -1j], [1j, 0]])
        z = np.diag([1, -1])
        eye = np.eye(2)
        h = 0.7 * np.kron(eye, y) + 0.6 * np.kron(z, eye) - 0.3 * np.kron(z, x)
        exact = np.mean(np.exp(-0.5 * np.linalg.eigvalsh(h)))
        backends = ["python"]
        if _rust.thermal_partition_kernel() is not None:
            backends.append("rust")
        for backend in backends:
            with self.subTest(backend=backend):
                result = estimate_thermal_partition(
                    hamiltonian, 0.5, samples=30000, seed=42, backend=backend
                )
                self.assertEqual(result.backend, backend)
                self.assertLess(abs(result.mean - exact), 7 * result.standard_error)
                self.assertAlmostEqual(
                    result.log_partition,
                    width * math.log(2) - 0.1 + math.log(result.mean),
                )

    def test_native_multiword_walk(self):
        if _rust.thermal_partition_kernel() is None:
            self.skipTest("Rust thermal kernel not built")
        n = 129
        # Every wire participates; the native arena must use three words.
        term = SparsePauliString(n, tuple((i, "Y") for i in range(n)), 0.5)
        result = estimate_thermal_partition(term, 0.4, samples=20000, seed=4, backend="rust")
        self.assertEqual(result.backend, "rust")
        self.assertLess(abs(result.mean - math.cosh(0.2)), 7 * result.standard_error)

    def test_identity_and_zero_temperature_parameter(self):
        result = estimate_thermal_partition(SparsePauliString(10000, (), -2.0), 0.7, samples=1)
        self.assertEqual(result.mean, 1)
        self.assertEqual(result.standard_error, 0)
        self.assertAlmostEqual(result.log_partition, 10000 * math.log(2) + 1.4)
        result = estimate_thermal_partition(PauliString("Y"), 0.0, samples=2)
        self.assertAlmostEqual(result.log_partition, math.log(2))
        self.assertIsNone(result.free_energy)

    def test_qbm_uses_all_couplings(self):
        model = QuantumBoltzmannMachine(
            2,
            1,
            beta=0.3,
            transverse_field=0.1,
            qite_steps=2,
            qite_samples=4,
            seed=42,
            observables=[("XYZ", 0.1)],
        )
        exact_log = model.exact_gibbs_state()[-1]
        estimate = model.estimate_partition_function(samples=20000, seed=32, backend="python")
        self.assertLess(abs(estimate.log_partition - exact_log), 0.02)
        larger = QuantumBoltzmannMachine(
            11,
            0,
            beta=0.2,
            transverse_field=0.0,
            qite_steps=1,
            qite_samples=2,
            seed=1,
            observables=[("X" + "I" * 10, 0.1)],
        )
        with self.assertRaises(ValidationError):
            larger.sample(1)


class NativeSafetyTests(unittest.TestCase):
    def test_panic_status_is_not_interpreted_as_output(self):
        for dtype, code in ((c_int32, -(1 << 31)), (c_size_t, np.iinfo(np.uintp).max - 1)):
            with self.assertRaises(BackendError):
                _rust._check_native_panic(code, SimpleNamespace(restype=dtype), ())
        self.assertEqual(_rust._check_native_panic(0, SimpleNamespace(restype=c_int32), ()), 0)

    def test_wide_pauli_matches_python(self):
        try:
            from openqml.sim import _cpu_kernels
        except ImportError:
            self.skipTest("C99 extension unavailable")
        self.assertTrue(hasattr(_cpu_kernels, "pauli_prop_run"))
        for width in (1, 63, 64, 65, 127, 128, 129, 257, 1024, 4097):
            with self.subTest(width=width):
                circuit = Circuit(width).rx(0.21, width - 1)
                if width > 1:
                    circuit = circuit.cx(0, width - 1).rxx(0.37, 0, width - 1)
                observable = SparsePauliString(width, tuple((i, "Z") for i in range(width)))
                c99 = PauliPropagationPlan(circuit, observable, backend="c99")
                python = PauliPropagationPlan(circuit, observable, backend="python")
                self.assertEqual(c99._active_width, width)
                self.assertIs(c99._c99_run, _cpu_kernels.pauli_prop_run)
                self.assertEqual(c99._init_x_words.shape, (1, (width + 63) // 64))
                self.assertEqual(c99._c99_q0s.dtype, np.dtype(np.intp))
                self.assertAlmostEqual(c99.run().expectation, python.run().expectation)
                self.assertAlmostEqual(c99.generator_overlap()[0], python.generator_overlap()[0])

    def test_native_aliases_dispatch_by_mask_words(self):
        try:
            from openqml.sim import _cpu_kernels as ck
        except ImportError:
            self.skipTest("C99 extension unavailable")
        self.assertTrue(hasattr(ck, "pauli_prop_run"))

        for width in (1, 64, 65, 129, 4097):
            with self.subTest(width=width):
                words = (width + 63) // 64
                x = np.zeros((1, words), dtype=np.uint64)
                z = x.copy()
                z[0, -1] = np.uint64(1) << np.uint64((width - 1) % 64)
                coefficients = np.ones(1, dtype=np.float64)
                gates = np.array([0], dtype=np.int32)
                q0 = np.array([width - 1], dtype=np.intp)
                q1 = np.array([-1], dtype=np.intp)
                angles = np.zeros((1, 3), dtype=np.float64)
                args = (x, z, coefficients, gates, q0, q1, angles, width, 0.0, -1, 10, 0.0)
                for entry in (ck.pauli_prop_run, ck.pauli_prop_run_u64, ck.pauli_prop_run_mw):
                    self.assertEqual(entry(*args)[0], -1.0)
                if words == 1:
                    self.assertEqual(ck.pauli_prop_run(x.ravel(), z.ravel(), *args[2:])[0], -1.0)

    def test_unified_native_handles_scalar_and_empty_inputs(self):
        try:
            from openqml.sim import _cpu_kernels as ck
        except ImportError:
            self.skipTest("C99 extension unavailable")
        self.assertTrue(hasattr(ck, "pauli_prop_run"))
        gates = np.empty(0, dtype=np.int32)
        indices = np.empty(0, dtype=np.intp)
        angles = np.empty((0, 3), dtype=np.float64)
        for width in (0, 65, 1024):
            words = max(1, (width + 63) // 64)
            for terms in (0, 1):
                with self.subTest(width=width, terms=terms):
                    masks = np.zeros((terms, words), dtype=np.uint64)
                    coefficients = np.full(terms, 2.5, dtype=np.float64)
                    result = ck.pauli_prop_run(
                        masks,
                        masks,
                        coefficients,
                        gates,
                        indices,
                        indices,
                        angles,
                        width,
                        0.0,
                        np.iinfo(np.intp).max,
                        10,
                        0.0,
                    )
                    self.assertEqual(result[0], 2.5 * terms)
                    self.assertEqual(result[5], terms)

    def test_multiword_rejects_unused_tail_and_nonfinite_inputs(self):
        try:
            from openqml.sim import _cpu_kernels as ck
        except ImportError:
            self.skipTest("C99 extension unavailable")
        self.assertTrue(hasattr(ck, "pauli_prop_run"))
        x = np.zeros((1, 2), dtype=np.uint64)
        z = x.copy()
        coefficients = np.ones(1, dtype=np.float64)
        gates = np.zeros(1, dtype=np.int32)
        q0 = np.zeros(1, dtype=np.int64)
        q1 = np.full(1, -1, dtype=np.int64)
        angles = np.zeros((1, 3), dtype=np.float64)

        def run():
            return ck.pauli_prop_run(
                x, z, coefficients, gates, q0, q1, angles, 65, 0.0, -1, 10, 0.0
            )

        x[0, 1] = 2
        with self.assertRaises(ValueError):
            run()
        x[0, 1] = 0
        coefficients[0] = np.nan
        with self.assertRaises(ValueError):
            run()
        coefficients[0] = 1.0
        angles[0, 1] = np.nan
        with self.assertRaises(ValueError):
            run()
        angles[0, 1] = 0.0
        q0[0] = 1 << 32  # Reject before a native index could narrow to zero.
        with self.assertRaises(ValueError):
            run()
        q0[0] = 0
        x = np.zeros((1, 1), dtype=np.uint64)  # A wide register needs two complete words.
        with self.assertRaises(ValueError):
            run()
        x = np.zeros((1, 2), dtype=np.uint64).astype(np.dtype(np.uint64).newbyteorder("S"))
        with self.assertRaises(ValueError):
            run()
        raw = np.zeros(17, dtype=np.uint8)
        x = raw[1:].view(np.uint64).reshape(1, 2)
        with self.assertRaises(ValueError):
            run()


class GeometryAndSemanticsTests(unittest.TestCase):
    def test_cost_decomposition(self):
        f = np.array([[2.0, 1.0], [1.0, 2.0]])
        u = np.array([[0.0, 0.5], [-0.5, 0.0]])
        costs = SLDGeometryResult(f, u, f / 4.0).compatibility_costs(spectral_gaps=[2, 2])
        self.assertEqual(costs.rank, 2)
        self.assertAlmostEqual(costs.fundamental_bound, 0.5)
        self.assertAlmostEqual(costs.probe_penalty, 0.5)
        self.assertAlmostEqual(costs.statistical_penalty, 1 / 3)
        self.assertAlmostEqual(costs.measurement_upper_penalty, 1 / 3)
        self.assertAlmostEqual(costs.joint_upper_bound, 5 / 3)

    def test_singular_geometry_does_not_report_finite_joint_bound(self):
        f = np.ones((2, 2))
        costs = SLDGeometryResult(f, np.zeros_like(f), f / 4.0).compatibility_costs()
        self.assertEqual(costs.rank, 1)
        self.assertTrue(math.isinf(costs.joint_sld_bound))
        self.assertIsNone(costs.measurement_upper_penalty)

    def test_fingerprint_exceeds_json_fast_path(self):
        circuit = Circuit(1, operations=(Operation("x", (0,)),) * 20000)
        proof = prove_equivalence(circuit, circuit)
        self.assertTrue(proof.proven)
        self.assertEqual(proof.source_fingerprint, proof.target_fingerprint)


if __name__ == "__main__":
    unittest.main()
