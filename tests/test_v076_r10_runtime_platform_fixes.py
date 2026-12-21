"""Regressions for runtime scheduling, estimator inputs, and model embedding."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from openqml.benchmarks import run_simulator_benchmark
from openqml.errors import BackendError, ResourceError, ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.qml.dropin import QuantumClassifier, QuantumRegressor
from openqml.qml.qnas import DifferentiableQuantumNAS, QNASConfig, QuantumCircuitPruner
from openqml.runtime.backends import BackendCapabilities, ExecutionOptions
from openqml.runtime.costs import (
    ExecutionProfile,
    SchedulingPolicy,
    SchedulingRequest,
    TrainingWorkload,
    _estimate_cost,
    estimate_cost,
)
from openqml.runtime.scheduler import QPUBackend

# =============================================================================
# 1. runtime/costs.py: SchedulingRequest.shots & _estimate_cost min_shots
# =============================================================================


class TestDefect1CostsShotsValidation:
    def _make_profile(self, *, min_shots: int = 100, max_shots: int = 10_000) -> ExecutionProfile:
        return ExecutionProfile(
            circuit_seconds=0.01,
            queue_seconds=0.5,
            shot_seconds=1e-4,
            cost_per_second=0.5,
            cost_per_shot=0.001,
            noise_bias=0.02,
            variance=1.0,
            shots=1024,
            min_shots=min_shots,
            max_shots=max_shots,
        )

    @pytest.mark.parametrize("bad_shots", [0, -1, -100, True, False, np.bool_(True), 10.5, "100"])
    def test_scheduling_request_rejects_invalid_shots(self, bad_shots) -> None:
        c = Circuit(2).h(0).cx(0, 1)
        obs = (PauliString("ZZ"),)
        with pytest.raises(ValidationError):
            SchedulingRequest(
                (c,),
                obs,
                "expectations",
                ExecutionOptions(),
                TrainingWorkload(),
                shots=bad_shots,
            )

    def test_scheduling_request_accepts_none_and_positive_int_or_np_int(self) -> None:
        c = Circuit(2).h(0)
        obs = (PauliString("ZZ"),)
        req_none = SchedulingRequest(
            (c,), obs, "expectations", ExecutionOptions(), TrainingWorkload(), shots=None
        )
        assert req_none.shots is None
        req_int = SchedulingRequest(
            (c,), obs, "expectations", ExecutionOptions(), TrainingWorkload(), shots=np.int64(256)
        )
        assert req_int.shots == 256
        assert type(req_int.shots) is int

    def test_estimate_cost_enforces_shots_on_non_exact_even_for_duck_typed_request(self) -> None:
        c = Circuit(2).h(0).cx(0, 1)
        obs = (PauliString("ZZ"),)
        prof = self._make_profile(min_shots=100, max_shots=10_000)
        pol = SchedulingPolicy(max_rmse=0.05)

        # Duck-typed request with shots=0 must NOT bypass min_shots or yield 0 variance
        fake_req_zero = SimpleNamespace(
            circuits=(c,),
            observables=obs,
            task="expectations",
            options=ExecutionOptions(),
            workload=TrainingWorkload(),
            shots=0,
        )
        with pytest.raises(ValidationError):
            _estimate_cost(prof, fake_req_zero, pol, exact=False, adjustable_shots=False)

        # Valid positive shots below min_shots must raise ResourceError
        req_low = SchedulingRequest(
            (c,), obs, "expectations", ExecutionOptions(), TrainingWorkload(), shots=50
        )
        with pytest.raises(ResourceError):
            estimate_cost(prof, req_low, pol, exact=False)

        # Valid shots above max_shots must raise ResourceError
        req_high = SchedulingRequest(
            (c,), obs, "expectations", ExecutionOptions(), TrainingWorkload(), shots=20_000
        )
        with pytest.raises(ResourceError):
            estimate_cost(prof, req_high, pol, exact=False)

        # Exact mode still allows shots=None and computes 0 shots / 0 rmse
        req_exact = SchedulingRequest(
            (c,), obs, "expectations", ExecutionOptions(), TrainingWorkload(), shots=None
        )
        ec = estimate_cost(prof, req_exact, SchedulingPolicy(), exact=True)
        assert ec.shots == 0
        assert ec.estimated_rmse == 0.0


# =============================================================================
# 2. runtime/scheduler.py: QPUBackend._validate_sync_result sample_batch
# =============================================================================


class TestDefect2QPUSampleBatchValidation:
    def _make_qpu(self, fn):
        class _DummyQPU:
            name = "dummy_qpu_r10_test"
            capabilities = BackendCapabilities(
                native_sampling=True,
                native_expectations=False,
                device_type="QPU",
            )

            def sample_batch(self, circuits, shots, *, options):
                return fn(circuits, shots, options)

        return QPUBackend(_DummyQPU())

    def test_valid_sample_batch_passes_for_qubits_and_clbits(self) -> None:
        qpu = self._make_qpu(
            lambda circuits, shots, options: [
                {"00": np.int64(shots // 2), "11": shots - shots // 2},
                {"0": shots},
            ]
        )
        c_no_clbits = Circuit(2).h(0).cx(0, 1)
        c_with_clbits = Circuit(2, num_clbits=1).h(0).measure(0, 0)
        res = qpu.sample_batch([c_no_clbits, c_with_clbits], 100, options=ExecutionOptions())
        assert res == [{"00": 50, "11": 50}, {"0": 100}]
        assert all(type(v) is int for row in res for v in row.values())

    @pytest.mark.parametrize(
        "bad_return",
        [
            "not_a_sequence",
            {"00": 100},  # mapping instead of sequence of mappings
            [{"00": 100}, {"00": 100}],  # wrong length (expected 1)
            [123],  # entry is not a mapping
            [{"NOT_BITS": 100}],  # non-binary characters
            [{"02": 100}],  # invalid digit
            [{"0": 100}],  # wrong bitstring width (expected 2)
            [{"000": 100}],  # wrong bitstring width (expected 2)
            [{0: 100}],  # non-str key
            [{"00": -1, "11": 101}],  # negative count
            [{"00": 50.0, "11": 50.0}],  # float count
            [{"00": True, "11": 99}],  # bool count
            [{"00": 50, "11": 49}],  # shot sum mismatch (99 != 100)
            [{}],  # empty dict when shots=100
        ],
    )
    def test_invalid_sample_batch_raises_backend_error(self, bad_return) -> None:
        qpu = self._make_qpu(lambda circuits, shots, options: bad_return)
        c = Circuit(2).h(0).cx(0, 1)
        with pytest.raises(BackendError):
            qpu.sample_batch([c], 100, options=ExecutionOptions())


# =============================================================================
# 3. qml/dropin.py: QuantumRegressor.fit rejects bool/complex/non-numeric y
# =============================================================================


class TestDefect3RegressorFitValidation:
    @pytest.mark.parametrize(
        "bad_y",
        [
            np.array([True, False, True, False, True, False]),
            np.array([1 + 2j, 2 - 1j, 0 + 0j, 1j, -1j, 3 + 0j]),
            np.array(["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"]),
        ],
    )
    def test_regressor_fit_rejects_bool_complex_string_targets(self, bad_y) -> None:
        X = np.random.default_rng(0).normal(size=(6, 3))
        reg = QuantumRegressor(epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05)
        with pytest.raises(ValidationError):
            reg.fit(X, bad_y)

    def test_regressor_fit_rejects_mismatched_1d_length(self) -> None:
        X = np.random.default_rng(1).normal(size=(6, 3))
        reg = QuantumRegressor(epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05)
        with pytest.raises(ValidationError):
            reg.fit(X, np.linspace(0.0, 1.0, 5))


# =============================================================================
# 4. qml/dropin.py: QuantumClassifier non-contiguous integer labels
# =============================================================================


class TestDefect4ClassifierNonContiguousLabels:
    @pytest.mark.parametrize(
        "labels",
        [
            np.array([5, 10, 5, 10, 5, 10, 5, 10]),
            np.array([0, 100, 0, 100, 0, 100, 0, 100]),
            np.array([-1, 1, -1, 1, -1, 1, -1, 1]),
            np.array([-10, 0, 25, -10, 0, 25, -10, 0, 25]),
        ],
    )
    def test_non_contiguous_and_negative_labels_no_ghost_classes(self, labels) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(len(labels), 3))
        expected_classes = np.unique(labels)

        clf = QuantumClassifier(epochs=3, seed=42, circuit_shape=(4, 1), lr=0.05)
        clf.fit(X, labels)

        assert np.array_equal(clf.classes_, expected_classes)
        assert clf.n_classes_ == len(expected_classes)

        probs = clf.predict_proba(X)
        assert probs.shape == (len(labels), len(expected_classes))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-9)

        preds = clf.predict(X)
        assert preds.shape == (len(labels),)
        assert set(preds.tolist()).issubset(set(expected_classes.tolist()))

        sc = clf.score(X, labels)
        assert 0.0 <= sc <= 1.0
        assert sc == pytest.approx(float(np.mean(preds == labels)))

        # Pickle round-trip preserves classes_ and predictions
        clf2 = pickle.loads(pickle.dumps(clf))
        assert np.array_equal(clf2.classes_, expected_classes)
        assert np.array_equal(clf2.predict(X), preds)

    def test_explicit_n_classes_contracts_preserved(self) -> None:
        rng = np.random.default_rng(11)
        X = rng.normal(size=(9, 3))

        # Explicit n_classes=3 with labels in [0, 2]
        clf = QuantumClassifier(n_classes=3, epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05)
        clf.fit(X, np.array([0, 2, 0, 2, 0, 2, 0, 2, 0]))
        assert clf.n_classes_ == 3
        assert clf.predict_proba(X).shape == (9, 3)

        # Explicit n_classes=2 with 3 distinct labels raises ValidationError
        clf2 = QuantumClassifier(n_classes=2, epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05)
        with pytest.raises(ValidationError):
            clf2.fit(X, np.array([0, 1, 2] * 3))


# =============================================================================
# 5. quickstart.py & qml/dropin.py: embed_quantum_layer hybrid wrapper flag
# =============================================================================


class TestDefect5EmbedQuantumLayerWrapperFlag:
    def test_embed_works_on_user_module_with_encoder_and_readout(self) -> None:
        torch = pytest.importorskip("torch")
        from openqml.quickstart import embed_quantum_layer

        class UserEncoderReadoutModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = torch.nn.Linear(4, 6)
                self.readout = torch.nn.Linear(6, 2)

            def forward(self, x):
                return self.readout(torch.relu(self.encoder(x)))

        model = UserEncoderReadoutModel()
        upgraded = embed_quantum_layer(model, target_layer="encoder", circuit_shape=(4, 1), seed=42)
        assert upgraded is model
        assert getattr(model.encoder, "_openqml_hybrid_wrapper", False) is True
        assert isinstance(model.readout, torch.nn.Linear)

        x = torch.randn(3, 4)
        out = model(x)
        assert out.shape == (3, 2)
        out.sum().backward()

        # Re-running embed_quantum_layer must NOT descend into the already-upgraded encoder's
        # internal in_proj/out_proj Linear layers; it should only see readout now.
        embed_quantum_layer(model, circuit_shape=(4, 1), seed=43)
        assert getattr(model.readout, "_openqml_hybrid_wrapper", False) is True

        # Now no raw nn.Linear remains outside OpenQML wrappers
        with pytest.raises(ValidationError, match="No torch.nn.Linear"):
            embed_quantum_layer(model, circuit_shape=(4, 1), seed=44)


# =============================================================================
# 6. qml/dropin.py: QuantumClassifier.score & QuantumRegressor.score shapes
# =============================================================================


class TestDefect6ScoreShapeSymmetry:
    def test_classifier_score_accepts_column_vector_rejects_arbitrary_2d(self) -> None:
        X = np.random.default_rng(3).normal(size=(6, 2))
        y = np.array([0, 1, 0, 1, 0, 1])
        clf = QuantumClassifier(epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05).fit(X, y)

        sc_1d = clf.score(X, y)
        sc_col = clf.score(X, y[:, None])
        assert sc_col == pytest.approx(sc_1d)

        # Shape (2, 3) has same total size (6) but MUST be rejected
        with pytest.raises(ValidationError):
            clf.score(X, np.array([[0, 1, 0], [1, 0, 1]]))

        # 3D (6, 1, 1) MUST be rejected
        with pytest.raises(ValidationError):
            clf.score(X, y[:, None, None])

    def test_regressor_score_handles_2d_fit_with_1d_score_symmetrically(self) -> None:
        X = np.random.default_rng(4).normal(size=(10, 3))
        y_1d = np.linspace(0.0, 1.0, 10)
        y_2d = y_1d[:, None]

        # Fit on 2D (n, 1), score on 1D (n,) and 2D (n, 1)
        reg_2d = QuantumRegressor(epochs=2, seed=42, circuit_shape=(4, 1), lr=0.05).fit(X, y_2d)
        assert reg_2d.predict(X).shape == (10, 1)
        sc_from_1d = reg_2d.score(X, y_1d)
        sc_from_2d = reg_2d.score(X, y_2d)
        assert np.isfinite(sc_from_1d)
        assert sc_from_1d == pytest.approx(sc_from_2d)

        # Wrong 1D length still rejected
        with pytest.raises(ValidationError):
            reg_2d.score(X, y_1d[:-1])


# =============================================================================
# 7. qml/qnas.py: QNASConfig immutability/hashability & observable width
# =============================================================================


class TestDefect7QNASConfigAndObservableWidth:
    def test_qnas_config_coerces_to_tuple_is_hashable_and_rejects_str_bytes(self) -> None:
        sq_list = ["rx", "ry"]
        ent_list = ["cx_ring"]
        cfg = QNASConfig(single_qubit_ops=sq_list, entangler_ops=ent_list)
        assert isinstance(cfg.single_qubit_ops, tuple)
        assert isinstance(cfg.entangler_ops, tuple)
        assert cfg.single_qubit_ops == ("rx", "ry")
        assert cfg.entangler_ops == ("cx_ring",)

        # Mutating caller lists does not affect config
        sq_list.append("INVALID")
        ent_list.append("INVALID")
        assert cfg.single_qubit_ops == ("rx", "ry")
        assert cfg.entangler_ops == ("cx_ring",)

        # Hashable
        assert isinstance(hash(cfg), int)

        # Reject str and bytes
        with pytest.raises(ValidationError):
            QNASConfig(single_qubit_ops="rx")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            QNASConfig(single_qubit_ops=b"rx")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            QNASConfig(entangler_ops="cx_ring")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            QNASConfig(entangler_ops=b"cx_ring")  # type: ignore[arg-type]

    def test_qnas_and_pruner_reject_mismatched_observable_width_immediately(self) -> None:
        cfg = QNASConfig(n_qubits=2, n_layers=1, steps=2, inner_steps=1, seed=42)

        # PauliString width mismatch
        with pytest.raises(ValidationError, match="qubit width"):
            DifferentiableQuantumNAS(cfg, observable=PauliString("ZZZ"))

        # Hamiltonian width mismatch
        with pytest.raises(ValidationError, match="qubit width"):
            DifferentiableQuantumNAS(cfg, observable=Hamiltonian((PauliString("Z"),)))

        # SparsePauliString width mismatch
        with pytest.raises(ValidationError, match="qubit width"):
            DifferentiableQuantumNAS(cfg, observable=SparsePauliString(3, ((0, "Z"),)))

        # SparseHamiltonian width mismatch
        with pytest.raises(ValidationError, match="qubit width"):
            DifferentiableQuantumNAS(
                cfg,
                observable=SparseHamiltonian((SparsePauliString(4, ((0, "Z"),)),)),
            )

        # Matching widths succeed
        nas = DifferentiableQuantumNAS(cfg, observable=PauliString("ZZ"))
        assert nas.observable == PauliString("ZZ")
        nas_sparse = DifferentiableQuantumNAS(
            cfg, observable=SparsePauliString(2, ((0, "Z"), (1, "Z")))
        )
        assert nas_sparse.observable.num_qubits == 2

        # Pruner also rejects mismatched width cleanly
        c = Circuit(2).rx(0.1, 0).cx(0, 1)
        pruner = QuantumCircuitPruner()
        with pytest.raises(ValidationError, match="qubit width"):
            pruner.prune(c, observable=PauliString("ZZZ"))


# =============================================================================
# 8. benchmarks.py: numpy integer acceptance & normalization
# =============================================================================


class TestDefect8BenchmarksNumpyIntegers:
    def test_run_simulator_benchmark_accepts_numpy_integers(self) -> None:
        suite = run_simulator_benchmark(
            qubit_counts=(np.int64(2), np.int32(3)),
            depth=np.int64(1),
            engines=("statevector_numpy",),
            n_warmup=np.int32(0),
            n_repeats=np.int64(1),
            n_trajectories=np.int64(8),
            mps_max_bond_dim=np.int32(8),
            include_noisy=False,
            seed=np.int64(42),
            pauli_truncation=0.0001,
            max_memory_mb=2048.0,
        )
        assert len(suite.results) > 0
        assert all(r.status == "ok" for r in suite.results)
        assert all(type(r.n_qubits) is int and type(r.depth) is int for r in suite.results)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"qubit_counts": (np.bool_(True),)},
            {"qubit_counts": (True,)},
            {"depth": np.bool_(True)},
            {"n_warmup": np.bool_(False)},
            {"n_repeats": np.bool_(True)},
            {"n_trajectories": np.bool_(True)},
            {"mps_max_bond_dim": np.bool_(True)},
            {"seed": np.bool_(False)},
        ],
    )
    def test_run_simulator_benchmark_rejects_booleans(self, kwargs) -> None:
        base = {
            "qubit_counts": (2,),
            "depth": 1,
            "engines": ("statevector_numpy",),
            "n_warmup": 0,
            "n_repeats": 1,
            "include_noisy": False,
        }
        base.update(kwargs)
        with pytest.raises(ValidationError):
            run_simulator_benchmark(
                **(
                    dict(
                        n_trajectories=10,
                        mps_max_bond_dim=3,
                        pauli_truncation=0.0001,
                        max_memory_mb=64,
                    )
                    | base
                )
            )
