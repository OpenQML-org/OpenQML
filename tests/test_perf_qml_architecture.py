"""Correctness, scaling, and performance tests for quantum-classical hybrid architectures."""

import math
import pickle
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.qml.architecture import (
    HybridArchitecture,
    QuantumCellSpec,
    _compile_cell_cached,
    _resolve_projection_plan,
)
from openqml.qml.cells import FeatureCircuitPlan
from openqml.qml.deep import DeepQuantumPlan
from openqml.qml.multiscale import MultiscalePlan


@pytest.mark.parametrize("module_name", ["openqml", "openqml.qml", "openqml.qml.architecture"])
def test_lazy_imports_no_heavy_frameworks(module_name):
    code = (
        f"import sys, {module_name}; "
        "loaded = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("pooling", [False, True])
@pytest.mark.parametrize("num_qubits", [1, 2, 3, 5, 16, 64])
@pytest.mark.parametrize("reupload", [True, False])
@pytest.mark.parametrize("encoding_version", [1, 2])
def test_feature_circuit_plan_exact_equivalence(pooling, num_qubits, reupload, encoding_version):
    kind = "qcnn" if pooling else "hardware-efficient"
    bond_qubits = 2 if num_qubits >= 4 else 1
    num_outputs = min(3, 3 * num_qubits)
    spec = QuantumCellSpec(
        kind=kind,
        num_qubits=num_qubits,
        depth=2,
        bond_qubits=bond_qubits,
        num_outputs=num_outputs,
        reupload=reupload,
        encoding_version=encoding_version,
        max_operations=500_000,
    )
    _compile_cell_cached.cache_clear()
    compiled = spec.compile()
    reference = FeatureCircuitPlan(
        spec.num_qubits,
        spec.depth,
        spec.num_outputs,
        spec.reupload,
        spec.max_operations,
        pooling,
        spec.bond_qubits,
        _initial_reupload=spec.encoding_version == 1,
    )
    assert compiled == reference
    assert compiled.spec.circuit.parameters == reference.spec.circuit.parameters
    assert compiled.to_dict() == reference.to_dict()


@pytest.mark.parametrize("num_qubits", [1, 2, 4, 5, 7, 16, 64])
@pytest.mark.parametrize("bond_qubits", [1, 2, 3])
@pytest.mark.parametrize("reupload", [True, False])
@pytest.mark.parametrize("encoding_version", [1, 2])
@pytest.mark.parametrize("pooling_version", [1, 2])
def test_multiscale_plan_exact_equivalence(
    num_qubits, bond_qubits, reupload, encoding_version, pooling_version
):
    spec = QuantumCellSpec(
        kind="multiscale",
        num_qubits=num_qubits,
        bond_qubits=bond_qubits,
        depth=2,
        num_outputs=3,
        reupload=reupload,
        encoding_version=encoding_version,
        pooling_version=pooling_version,
        max_operations=500_000,
    )
    _compile_cell_cached.cache_clear()
    compiled = spec.compile()
    reference = MultiscalePlan(
        spec.num_qubits,
        spec.bond_qubits,
        spec.depth,
        spec.num_outputs,
        reupload=spec.reupload,
        max_operations=spec.max_operations,
        _initial_reupload=spec.encoding_version == 1,
        _preserve_old_pooling=spec.pooling_version == 1,
    )
    assert compiled == reference
    assert compiled.spec.circuit.parameters == reference.spec.circuit.parameters
    assert compiled.retained_wires == reference.retained_wires
    assert compiled.scales == reference.scales
    assert compiled.to_dict() == reference.to_dict()


@pytest.mark.parametrize("num_qubits", [1, 2, 4, 16, 64])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("reupload", [True, False])
def test_residual_channel_plan_exact_equivalence(num_qubits, depth, reupload):
    spec = QuantumCellSpec(
        kind="residual-channel",
        num_qubits=num_qubits,
        depth=depth,
        reupload=reupload,
        initial_mixing=0.25,
        max_operations=500_000,
    )
    _compile_cell_cached.cache_clear()
    compiled = spec.compile()
    reference = DeepQuantumPlan(
        spec.num_qubits,
        spec.depth,
        spec.reupload,
        spec.initial_mixing,
        spec.max_operations,
    )
    assert compiled == reference
    assert compiled.spec.circuit.parameters == reference.spec.circuit.parameters
    assert compiled.initialization_pairs == reference.initialization_pairs
    assert compiled.initialization_values == reference.initialization_values
    assert compiled.to_dict() == reference.to_dict()


@pytest.mark.parametrize("kind", ["hardware-efficient", "qcnn", "multiscale", "residual-channel"])
def test_1000_qubit_plan_exact_equivalence(kind):
    spec = QuantumCellSpec(
        kind=kind,
        num_qubits=1000,
        depth=1,
        num_outputs=3,
        max_operations=1_000_000,
    )
    _compile_cell_cached.cache_clear()
    compiled = spec.compile()
    if kind in {"hardware-efficient", "qcnn"}:
        reference = FeatureCircuitPlan(
            spec.num_qubits,
            spec.depth,
            spec.num_outputs,
            spec.reupload,
            spec.max_operations,
            kind == "qcnn",
            spec.bond_qubits,
            _initial_reupload=spec.encoding_version == 1,
        )
    elif kind == "multiscale":
        reference = MultiscalePlan(
            spec.num_qubits,
            spec.bond_qubits,
            spec.depth,
            spec.num_outputs,
            reupload=spec.reupload,
            max_operations=spec.max_operations,
            _initial_reupload=spec.encoding_version == 1,
            _preserve_old_pooling=spec.pooling_version == 1,
        )
    else:
        reference = DeepQuantumPlan(
            spec.num_qubits,
            spec.depth,
            spec.reupload,
            spec.initial_mixing,
            spec.max_operations,
        )
    assert compiled == reference
    assert compiled.spec.circuit.parameters == reference.spec.circuit.parameters
    assert compiled.to_dict() == reference.to_dict()


def test_unlimited_qubit_architecture_roundtrip_and_scaling():
    spec_2000 = QuantumCellSpec(
        kind="hardware-efficient",
        num_qubits=2000,
        depth=2,
        num_outputs=3,
        max_operations=1_000_000,
    )
    arch = HybridArchitecture(
        16,
        8,
        hidden_features=32,
        depth=20,
        quantum=spec_2000,
        max_parameters=50_000_000,
        max_memory_mb=2048,
    )
    payload = arch.to_dict()
    restored = HybridArchitecture.from_dict(payload)
    assert restored.fingerprint == arch.fingerprint
    assert restored.parameters == arch.parameters

    pickled = pickle.loads(pickle.dumps(arch))
    assert pickled.fingerprint == arch.fingerprint

    profile = arch.resource_profile(batch_size=4, active_depth=10)
    assert profile["parameters"] == sum(math.prod(p.shape) for p in arch.parameters)
    assert profile["active_depth"] == 10
    assert len(profile["quantum_cells"]) == 10

    params = arch.initial_parameters(seed=7, dtype="float32")
    arch.validate_parameters(params)


def test_5000_qubit_cell_compilation():
    spec = QuantumCellSpec(
        kind="hardware-efficient",
        num_qubits=5000,
        depth=1,
        num_outputs=3,
        max_operations=1_000_000,
    )
    _compile_cell_cached.cache_clear()
    plan = spec.compile()
    assert plan.num_qubits == 5000
    assert len(plan.spec.input_parameters) == 5000
    assert len(plan.spec.weight_parameters) == 20_000
    assert len(plan.spec.circuit.operations) == 25_000


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_vectorized_residual_channel_initialization_exact(dtype):
    spec = QuantumCellSpec(
        kind="residual-channel",
        num_qubits=120,
        depth=2,
        initial_mixing=0.2,
        max_operations=500_000,
    )
    arch = HybridArchitecture(
        8,
        4,
        hidden_features=16,
        depth=4,
        quantum=spec,
        max_parameters=10_000_000,
        max_memory_mb=1024,
    )
    params = arch.initial_parameters(seed=123, dtype=dtype)
    arch.validate_parameters(params)

    rng = np.random.default_rng(123)
    expected_mix = 2.0 * math.asin(math.sqrt(0.2))
    for p in arch.parameters:
        if p.initialization in {"zeros", "ones"}:
            expected = np.full(p.shape, int(p.initialization == "ones"), dtype=dtype)
        else:
            expected = rng.normal(size=p.shape).astype(dtype) * p.scale
            if p.role == "quantum":
                cell = arch.cells[int(p.name.split("_")[1])]
                for a, b in cell.initialization_pairs:
                    expected[b] = -expected[a]
                for idx, val in cell.initialization_values:
                    expected[idx] = val
                for idx, _ in cell.initialization_values:
                    assert np.isclose(params[p.name][idx], expected_mix, rtol=1e-6)
        assert np.array_equal(params[p.name], expected)


def test_mutation_isolation_for_to_dict_and_resource_profile():
    spec = QuantumCellSpec(kind="hardware-efficient", num_qubits=8, depth=2, num_outputs=3)
    arch = HybridArchitecture(8, 4, hidden_features=16, depth=4, quantum=spec)
    fp0 = arch.fingerprint

    d1 = arch.to_dict()
    d1["quantum"][0]["num_qubits"] = 999
    d1["depth"] = 999
    assert arch.to_dict()["quantum"][0]["num_qubits"] == 8
    assert arch.to_dict()["depth"] == 4
    assert arch.fingerprint == fp0

    rp1 = arch.resource_profile()
    rp1["parameters_by_role"]["quantum"] = -1
    rp1["projection_representations"]["block_0_encode"] = "corrupted"
    rp1["quantum_cells"][0]["num_qubits"] = -1
    rp1["quantum_roles"][0].append("corrupted")

    rp2 = arch.resource_profile()
    assert rp2["parameters_by_role"]["quantum"] > 0
    assert rp2["projection_representations"]["block_0_encode"] in {"dense", "tensor-train"}
    assert rp2["quantum_cells"][0]["num_qubits"] == 8
    assert rp2["quantum_roles"][0] == [""]


@pytest.mark.parametrize("kind", ["hardware-efficient", "qcnn", "multiscale", "residual-channel"])
def test_max_operations_resource_error(kind):
    spec = QuantumCellSpec(
        kind=kind,
        num_qubits=20,
        depth=2,
        num_outputs=3,
        max_operations=10,
    )
    _compile_cell_cached.cache_clear()
    with pytest.raises(ResourceError):
        spec.compile()


def test_parameter_validation_errors():
    arch = HybridArchitecture(
        4,
        2,
        hidden_features=8,
        depth=2,
        quantum=QuantumCellSpec(kind="hardware-efficient", num_qubits=4, depth=1),
    )
    params = arch.initial_parameters(seed=0)
    arch.validate_parameters(params)

    missing = dict(params)
    missing.pop("stem_weight")
    with pytest.raises(ValidationError):
        arch.validate_parameters(missing)

    extra = dict(params)
    extra["unexpected"] = np.zeros((1,))
    with pytest.raises(ValidationError):
        arch.validate_parameters(extra)

    bad_shape = dict(params)
    bad_shape["stem_weight"] = np.zeros((1, 1))
    with pytest.raises(ValidationError):
        arch.validate_parameters(bad_shape)


def test_factory_constructors_smoke():
    models = [
        HybridArchitecture.convolutional(4, 2, hidden_features=8, depth=2),
        HybridArchitecture.transformer(4, 2, hidden_features=8, depth=2),
        HybridArchitecture.graph_network(4, 2, hidden_features=8, depth=2, order=1),
        HybridArchitecture.graph_network(4, 2, hidden_features=8, depth=2, order=2),
        HybridArchitecture.kan(4, 2, hidden_features=8, depth=2),
        HybridArchitecture.recurrent(4, 2, hidden_features=8, depth=2),
        HybridArchitecture.generative(4, visible_qubits=2, hidden_features=8, depth=2),
        HybridArchitecture.language_model(vocab_qubits=2, hidden_features=8, depth=1),
        HybridArchitecture.deep(4, 2, num_qubits=4, hidden_features=8, depth=2),
    ]
    for model in models:
        restored = HybridArchitecture.from_dict(model.to_dict())
        assert restored.fingerprint == model.fingerprint
        params = model.initial_parameters(seed=1)
        model.validate_parameters(params)


def test_linear_scaling_and_perf_budget():
    spec_200 = QuantumCellSpec(
        kind="hardware-efficient",
        num_qubits=200,
        depth=2,
        num_outputs=3,
        max_operations=1_000_000,
    )
    spec_1000 = QuantumCellSpec(
        kind="hardware-efficient",
        num_qubits=1000,
        depth=2,
        num_outputs=3,
        max_operations=1_000_000,
    )

    _compile_cell_cached.cache_clear()
    t0 = time.perf_counter()
    spec_200.compile()
    dt_200 = time.perf_counter() - t0

    _compile_cell_cached.cache_clear()
    t1 = time.perf_counter()
    spec_1000.compile()
    dt_1000 = time.perf_counter() - t1

    # 5x qubit increase should scale linearly (~5x), well below quadratic (25x).
    assert dt_1000 < max(dt_200 * 12.0, 0.25)

    # Deep 200-block HybridArchitecture cold build should stay fast.
    _compile_cell_cached.cache_clear()
    _resolve_projection_plan.cache_clear()
    spec_50 = QuantumCellSpec(
        kind="hardware-efficient",
        num_qubits=50,
        depth=2,
        num_outputs=3,
        max_operations=1_000_000,
    )
    t2 = time.perf_counter()
    arch = HybridArchitecture(
        16,
        8,
        hidden_features=32,
        depth=200,
        quantum=spec_50,
        max_parameters=50_000_000,
        max_memory_mb=2048,
    )
    dt_arch = time.perf_counter() - t2
    assert dt_arch < 0.25
    assert len(arch.cells) == 200


def test_generalized_quantum_activation_readouts_and_topology():
    from openqml import QuantumActivationPlan, QuantumCellSpec
    from openqml.errors import ResourceError, ValidationError
    from openqml.sim.dense import expectation

    original = QuantumActivationPlan(depth=2, num_outputs=3)
    assert original.num_qubits == 1 and len(original.spec.circuit.operations) == 6
    assert tuple(o.paulis for o in original.spec.observables) == ("X", "Y", "Z")
    assert original.initialization_values == (
        (0, 1.0),
        (2, 1.0),
        (4, 1.0),
        (6, 2.0),
        (8, 2.0),
        (10, 2.0),
    )
    auto = QuantumActivationPlan(depth=1, num_outputs=10)
    assert auto.num_qubits == 4 and len(auto.spec.observables) == 10
    plan = QuantumActivationPlan(
        depth=2,
        num_outputs=15,
        num_qubits=2,
        entangling_edges=((1, 0),),
        initial_frequencies=(0.25, 3.0),
        max_memory_mb=8,
    )
    assert len(plan.spec.circuit.operations) == 14
    assert len(plan.spec.weight_parameters) == 24
    assert len(set(o.sites for o in plan.spec.observables)) == 15
    assert len(plan.spec.observables[-1].sites) == 2
    assert plan.initialization_values[:6] == tuple((i, 0.25) for i in range(0, 12, 2))
    bind = {name: 0.3 for name in plan.spec.circuit.parameters}
    readouts = np.array([expectation(plan.spec.circuit, o, bind) for o in plan.spec.observables])
    assert readouts.shape == (15,) and np.max(np.abs(readouts)) <= 1 + 1e-12
    # The complete nonidentity Pauli basis of a normalized 2q pure state.
    assert np.sum(readouts**2) == pytest.approx(3.0, abs=2e-12)
    cell = QuantumCellSpec(kind="activation", num_qubits=3, num_outputs=20, depth=1).compile()
    assert cell.spec.circuit.num_qubits == 3 and len(cell.spec.observables) == 20
    with pytest.raises(ValidationError, match="Pauli basis"):
        QuantumActivationPlan(num_qubits=2, num_outputs=16)
    with pytest.raises(ValidationError, match="max_operations"):
        QuantumActivationPlan(num_qubits=2, num_outputs=5, depth=2, max_operations=13)
    with pytest.raises(ResourceError, match="memory budget"):
        QuantumActivationPlan(num_qubits=1000, num_outputs=3000, max_memory_mb=0.01)
