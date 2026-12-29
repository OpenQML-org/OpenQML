"""A shared model program, real training, depth growth and network-level budgets."""

import copy
import json

import numpy as np
import pytest

import openqml as q
from tests._comparison import arrays_close, arrays_equal, tensors_close


def architecture(**options):
    defaults = dict(
        input_features=2,
        output_features=1,
        hidden_features=4,
        depth=3,
        quantum=q.QuantumCellSpec(num_qubits=2),
        rematerialize=True,
    )
    defaults.update(options)
    return q.HybridArchitecture(**defaults)


def test_shared_layout_identity_growth_and_architecture_roundtrip():
    plan = architecture()
    parameters = plan.initial_parameters(19)
    x = np.random.default_rng(20).normal(size=(2, 3, 2))
    baseline = (x @ parameters["stem_weight"] + parameters["stem_bias"]) @ parameters[
        "readout_weight"
    ]
    baseline += parameters["readout_bias"]
    for depth in range(4):
        if not arrays_close(plan.evaluate(parameters, x, active_depth=depth), baseline, atol=1e-14):
            pytest.fail("Numerical results differ.")
    restored = q.HybridArchitecture.from_dict(plan.to_dict())
    if restored.fingerprint != plan.fingerprint:
        pytest.fail("Unexpected result.")
    if restored.parameters != plan.parameters:
        pytest.fail("Unexpected result.")
    profile = plan.resource_profile(active_depth=1)
    if not (profile["active_depth"] == 1 and profile["depth"] == 3):
        pytest.fail("Unexpected result.")
    if not (profile["projection_parameters"] <= profile["dense_projection_parameters"]):
        pytest.fail("Unexpected result.")
    with pytest.raises(q.ResourceError):
        architecture(depth=10000, max_parameters=100)
    with pytest.raises(q.ValidationError):
        plan.evaluate({"wrong": np.ones(2)}, x)


@pytest.mark.parametrize("kind", ["qcnn", "multiscale"])
def test_legacy_checkpoint_encoding_and_new_reuploads(kind):
    plan = architecture(depth=1, quantum=q.QuantumCellSpec(kind=kind, num_qubits=2, depth=2))
    saved = plan.to_dict()
    if q.HybridArchitecture.from_dict(saved).fingerprint != plan.fingerprint:
        pytest.fail("Unexpected result.")
    if saved["quantum"][0].pop("encoding_version") != 2:
        pytest.fail("Unexpected result.")
    legacy = q.HybridArchitecture.from_dict(saved)
    if legacy.to_dict() != saved:
        pytest.fail("Unexpected result.")
    if legacy.fingerprint == plan.fingerprint:
        pytest.fail("Unexpected result.")
    current, old = (p.cells[0].to_spec() for p in (plan, legacy))
    if current.weight_parameters != old.weight_parameters:
        pytest.fail("Unexpected result.")
    encoded = old.circuit.operations[:2]
    tail = list(old.circuit.operations[2:])
    for gate in encoded:
        tail.remove(gate)
    if current.circuit.operations != encoded + tuple(tail):
        pytest.fail("Unexpected result.")


def test_born_memory_admits_width_and_povm_workspace_before_building():
    cell = q.QuantumCellSpec(kind="memory", num_qubits=3, memory_qubits=2)
    with pytest.raises(q.ValidationError, match="cell widths must match"):
        architecture(
            depth=1,
            output_features=2,
            quantum=cell,
            operators=q.OperatorSpec.born_readout(memory=True),
        )
    head = q.OperatorSpec.born_readout(2, memory=True, measurement="povm", memory_qubits=2)
    with pytest.raises(q.ResourceError, match="POVM frame"):
        architecture(depth=1, output_features=4, quantum=cell, operators=head, max_memory_mb=0.01)
    plan = architecture(depth=1, output_features=4, quantum=cell, operators=head, max_memory_mb=1)
    params = plan.initial_parameters(2)
    if not arrays_close(plan.evaluate(params, np.ones((1, 2, 2))).sum(-1), 1):
        pytest.fail("Numerical results differ.")


def test_one_model_program_has_matching_torch_jax_flax_outputs_and_gradients():
    torch = pytest.importorskip("torch")
    jax, jnp = pytest.importorskip("jax"), pytest.importorskip("jax.numpy")
    plan = architecture(
        depth=2,
        quantum=(
            q.QuantumCellSpec(num_qubits=2),
            q.QuantumCellSpec(kind="residual-channel", num_qubits=2, depth=1),
        ),
    )
    parameters = plan.initial_parameters(7, dtype="float32")
    for i in range(plan.depth):
        parameters[f"block_{i}_gain_q"] = np.asarray(0.2, dtype="float32")
        parameters[f"block_{i}_gain_ff"] = np.asarray(-0.1, dtype="float32")
    x = np.random.default_rng(5).normal(size=(3, 2)).astype("float32")
    expected = plan.evaluate(parameters, x)
    model = plan.build("torch", backend="torch")
    with torch.no_grad():
        for name, value in parameters.items():
            model.values[name].copy_(torch.from_numpy(value))
    y = model(torch.from_numpy(x))
    y.square().sum().backward()
    if not arrays_close(y.detach(), expected, atol=2e-6, rtol=2e-5):
        pytest.fail("Numerical results differ.")
    functional = plan.build("jax", backend="jax")
    values = {name: jnp.asarray(value) for name, value in parameters.items()}
    got = jax.jit(functional)(values, jnp.asarray(x))
    gradient = jax.jit(jax.grad(lambda p: jnp.sum(functional(p, jnp.asarray(x)) ** 2)))(values)
    if not arrays_close(got, expected, atol=2e-6, rtol=2e-5):
        pytest.fail("Numerical results differ.")
    for name in ("stem_weight", "block_0_quantum", "block_1_quantum", "readout_weight"):
        if not arrays_close(model.values[name].grad, gradient[name], atol=3e-5, rtol=3e-4):
            pytest.fail("Numerical results differ.")
    if not (np.linalg.norm(gradient["block_0_quantum"]) > 0):
        pytest.fail("Unexpected result.")
    if not (np.linalg.norm(gradient["block_1_quantum"]) > 0):
        pytest.fail("Unexpected result.")
    pytest.importorskip("flax")
    linen = plan.build("flax", backend="jax")
    variables = linen.init(jax.random.key(2), jnp.asarray(x))
    if set(variables["params"]) != set(values):
        pytest.fail("Unexpected result.")
    if not arrays_close(
        jax.jit(linen.apply)({"params": values}, jnp.asarray(x)), got, atol=2e-6, rtol=2e-5
    ):
        pytest.fail("Numerical results differ.")


def test_torch_progressive_training_preserves_parameter_identity_optimizer_age_and_resume(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(23)
    plan = architecture()
    model = plan.build("torch", backend="torch", active_depth=1, dtype=torch.float64)
    trainer = model.trainer(
        lr=0.02, microbatch_size=2, depth_schedule=q.DepthSchedule(((0, 1), (3, 2), (7, 3)))
    )
    x = torch.tensor([[-1.0, -0.5], [-0.4, 0.2], [0.3, 0.6], [1.0, -0.2]], dtype=torch.float64)
    batch = (x, (x[:, :1] - 0.4 * x[:, 1:]))

    def loss(network, b):
        return (network(b[0]) - b[1]).square().mean()

    ids = {name: id(p) for name, p in model.values.items()}
    inactive = {
        name: value.detach().clone()
        for name, value in model.values.items()
        if name.startswith("block_1_") or name.startswith("block_2_")
    }
    initial = float(loss(model, batch).detach())
    for _ in range(3):
        trainer.step(batch, loss)
    for name, value in inactive.items():
        if not tensors_close(model.values[name], value, atol=0, rtol=0):
            pytest.fail("Numerical results differ.")
        if model.values[name] in trainer.optimizer.state:
            pytest.fail("Unexpected result.")
    before = model(x).detach()
    model.activate_depth(2)
    if not tensors_close(model(x), before, atol=0, rtol=0):
        pytest.fail("Numerical results differ.")
    if ids != {name: id(p) for name, p in model.values.items()}:
        pytest.fail("Unexpected result.")
    trainer.step(batch, loss)
    if int(trainer.optimizer.state[model.values["stem_weight"]]["step"]) != 4:
        pytest.fail("Unexpected result.")
    if int(trainer.optimizer.state[model.values["block_1_gain_q"]]["step"]) != 1:
        pytest.fail("Unexpected result.")
    if model.values["block_2_gain_q"] in trainer.optimizer.state:
        pytest.fail("Unexpected result.")
    for _ in range(5):
        trainer.step(batch, loss)
    if not (float(loss(model, batch).detach()) < initial):
        pytest.fail("Unexpected result.")
    if not (
        any(
            not torch.equal(model.values[name], inactive[name])
            for name in inactive
            if name.startswith("block_1_")
        )
    ):
        pytest.fail("Unexpected result.")
    trainer.save(tmp_path / "network.pt")
    saved = copy.deepcopy(model.state_dict())
    trainer.step(batch, loss)
    expected = {name: p.detach().clone() for name, p in model.values.items()}
    other = plan.build("torch", backend="torch", dtype=torch.float64).trainer(
        lr=0.02, microbatch_size=2
    )
    other.load(tmp_path / "network.pt")
    if other.network.active_depth != saved["_extra_state"]["active_depth"]:
        pytest.fail("Unexpected result.")
    other.step(batch, loss)
    for name, value in expected.items():
        if not tensors_close(other.network.values[name], value, atol=0, rtol=0):
            pytest.fail("Numerical results differ.")
    bad = architecture(hidden_features=5).build("torch", backend="torch").trainer()
    before = bad.network.values["stem_weight"].detach().clone()
    with pytest.raises(q.ValidationError, match="architecture"):
        bad.load(tmp_path / "network.pt")
    if not tensors_close(bad.network.values["stem_weight"], before, atol=0, rtol=0):
        pytest.fail("Numerical results differ.")


def test_jax_stagewise_adamw_freezes_inactive_state_and_resumes_curriculum(tmp_path):
    jax, jnp = pytest.importorskip("jax"), pytest.importorskip("jax.numpy")
    optax = pytest.importorskip("optax")
    plan = architecture()
    model = plan.build("jax", backend="jax", active_depth=1)

    def loss(m, parameters, batch):
        return jnp.mean((m(parameters, batch[0]) - batch[1]) ** 2, axis=-1)

    trainer = model.trainer(
        optax.adamw(0.02, weight_decay=0.1),
        loss,
        key=jax.random.key(23),
        microbatch_size=2,
        depth_schedule=q.DepthSchedule(((0, 1), (3, 2), (7, 3))),
    )
    x = jnp.asarray([[-1.0, -0.5], [-0.4, 0.2], [0.3, 0.6], [1.0, -0.2]])
    batch = (x, x[:, :1] - 0.4 * x[:, 1:])
    before = {name: np.asarray(value).copy() for name, value in trainer.parameters.items()}
    state = jax.tree_util.tree_map(
        lambda value: np.asarray(value).copy(), trainer.optimizer_state["block_1"]
    )
    for _ in range(3):
        trainer.step(batch)
    for name, value in before.items():
        if name.startswith("block_1_") or name.startswith("block_2_"):
            if not arrays_equal(trainer.parameters[name], value):
                pytest.fail("Numerical results differ.")
    for old, current in zip(
        jax.tree_util.tree_leaves(state),
        jax.tree_util.tree_leaves(trainer.optimizer_state["block_1"]),
        strict=True,
    ):
        if not arrays_equal(old, current):
            pytest.fail("Numerical results differ.")
    if not arrays_equal(
        trainer.model(trainer.parameters, x), trainer.model.with_depth(2)(trainer.parameters, x)
    ):
        pytest.fail("Numerical results differ.")
    metrics = trainer.step(batch)
    if metrics["active_depth"] != 2:
        pytest.fail("Unexpected result.")
    if int(trainer.optimizer_state["shared"][0].count) != 4:
        pytest.fail("Unexpected result.")
    if int(trainer.optimizer_state["block_1"][0].count) != 1:
        pytest.fail("Unexpected result.")
    trainer.save(tmp_path / "network.npz")
    trainer.step(batch)
    expected = trainer.parameters
    other = model.trainer(
        optax.adamw(0.02, weight_decay=0.1), loss, key=jax.random.key(4), microbatch_size=2
    )
    with np.load(tmp_path / "network.npz", allow_pickle=False) as archive:
        leaves = {name: archive[name] for name in archive.files if name != "metadata"}
        metadata = json.loads(str(archive["metadata"]))
    if metadata["format"] != "openqml.network.training.v2":
        pytest.fail("Unexpected result.")
    legacy = dict(
        metadata,
        format="openqml.network.training.v1",
        tree=str(jax.tree_util.tree_structure((other.parameters, other.optimizer_state))),
    )
    np.savez(tmp_path / "legacy.npz", metadata=json.dumps(legacy), **leaves)
    other.load(tmp_path / "legacy.npz")
    if other.updates != metadata["updates"]:
        pytest.fail("Unexpected result.")
    del metadata["updates"]
    np.savez(tmp_path / "invalid.npz", metadata=json.dumps(metadata), **leaves)
    before = other.parameters
    with pytest.raises(q.ValidationError, match="Malformed network checkpoint state"):
        other.load(tmp_path / "invalid.npz")
    if other.parameters is not before:
        pytest.fail("Unexpected result.")
    other.load(tmp_path / "network.npz")
    other.step(batch)
    for name in expected:
        if not arrays_equal(other.parameters[name], expected[name]):
            pytest.fail("Numerical results differ.")
    if other.depth_schedule != trainer.depth_schedule:
        pytest.fail("Unexpected result.")


def test_network_scheduler_finds_mixed_devices_under_a_shared_budget(monkeypatch):
    from openqml import backends

    class Device:
        def __init__(self, name, kind, available=True):
            self.name, self.available, self.calls = name, available, []
            self.capabilities = q.BackendCapabilities(
                native_expectations=True, device_type=kind, exact_expectations=kind != "QPU"
            )

        def is_available(self):
            return self.available

        def expectations_batch(self, circuits, observables, *, options):
            self.calls.append(len(circuits))
            return q.expectations_batch(circuits, observables, backend="numpy", **options.__dict__)

    qpu, cpu = Device("architecture-qpu", "QPU"), Device("cpu", "CPU")
    for device in (qpu, cpu, Device("gpu", "GPU", False)):
        monkeypatch.setitem(backends._REGISTRY, device.name, device)
    profiles = {
        name: q.ExecutionProfile(
            seconds,
            queue_seconds=0,
            cost_per_second=0,
            noise_bias=0,
            relative_uncertainty=0,
            cost_per_job=cost,
            max_batch_size=256,
            source="synthetic_test",
        )
        for name, seconds, cost in ((qpu.name, 0.001, 4), (cpu.name, 1, 0))
    }
    ledger = q.BudgetLedger(16)
    runtime = q.CostAwareBackend(
        profiles=profiles, policy=q.SchedulingPolicy(max_cost=8), ledger=ledger
    )
    plan = architecture(depth=2, quantum=q.QuantumCellSpec(num_qubits=1))
    scheduled = plan.schedule(scheduler=runtime, workload=q.TrainingWorkload(batch_size=3))
    if {stage.backend for stage in scheduled.stages} != {qpu.name, cpu.name}:
        pytest.fail("Unexpected result.")
    if not (scheduled.forecast.upper_cost == 8 and scheduled.forecast.upper_seconds < 12):
        pytest.fail("Unexpected result.")
    if not (not qpu.calls and not cpu.calls):
        pytest.fail("Unexpected result.")
    torch = pytest.importorskip("torch")
    model = plan.build("torch", backend=runtime, dtype=torch.float64)
    with torch.no_grad():
        for i in range(2):
            model.values[f"block_{i}_gain_q"].fill_(0.2)
    ids = {name: id(value) for name, value in model.values.items()}
    trainer = model.trainer(lr=0.001, microbatch_size=3)
    batch = (
        torch.tensor([[0.2, 0.4], [-0.1, 0.5], [0.3, -0.2]], dtype=torch.float64),
        torch.ones((3, 1), dtype=torch.float64),
    )

    def loss(network, b):
        return (network(b[0]) - b[1]).square().mean()

    trainer.step(batch, loss)
    if not (qpu.calls):
        pytest.fail("Unexpected result.")
    if ledger.reserved != 8:
        pytest.fail("Unexpected result.")
    submitted = list(qpu.calls)
    qpu.available = False
    trainer.step(batch, loss)
    if qpu.calls != submitted:
        pytest.fail("Unexpected result.")
    if ledger.reserved != 8:
        pytest.fail("Unexpected result.")
    if ids != {name: id(value) for name, value in model.values.items()}:
        pytest.fail("Unexpected result.")
    if int(trainer.optimizer.state[model.values["stem_weight"]]["step"]) != 2:
        pytest.fail("Unexpected result.")
    qpu.available = True
    impossible = q.CostAwareBackend(
        profiles=profiles, policy=q.SchedulingPolicy(max_cost=8, max_seconds=0.01)
    )
    with pytest.raises(q.ResourceError):
        plan.schedule(scheduler=impossible, workload=q.TrainingWorkload(batch_size=3))


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_integrated_native_training_reserves_shared_budget_before_updates(framework):
    package = pytest.importorskip(framework)
    ledger = q.BudgetLedger(2)
    runtime = q.CostAwareBackend(
        profiles={
            "cpu": q.ExecutionProfile(
                0.01,
                queue_seconds=0,
                cost_per_second=0,
                cost_per_circuit=0.1,
                relative_uncertainty=0,
            )
        },
        workload=q.TrainingWorkload(classical_cost_per_step=0.1),
        ledger=ledger,
    )
    plan = architecture(depth=2, quantum=q.QuantumCellSpec(num_qubits=1))
    model = plan.build(framework, backend=runtime)
    if framework == "torch":
        with pytest.raises(q.ValidationError, match="tensor meshes"):
            plan.build("torch", backend=runtime, tensor_mesh=object(), interconnect=object())
        x = package.tensor([[0.1, 0.3], [0.3, -0.1], [0.4, 0.2]])
        trainer = model.trainer(microbatch_size=3)

        def update():
            return trainer.step(
                {"target": x[:, 0], "x": x},
                lambda m, b: (m(b["x"])[:, 0] - b["target"]).square().mean(),
            )
    else:
        optax = pytest.importorskip("optax")
        jnp = pytest.importorskip("jax.numpy")
        x = jnp.asarray([[0.1, 0.3], [0.3, -0.1], [0.4, 0.2]])
        trainer = model.trainer(
            optax.adam(0.01),
            lambda m, p, b: (m(p, b["x"])[:, 0] - b["target"]) ** 2,
            key=package.random.key(7),
            microbatch_size=3,
        )

        def update():
            return trainer.step({"target": x[:, 0], "x": x})

    if ledger.reserved != 0:
        pytest.fail("Unexpected result.")
    update()
    if ledger.reserved != pytest.approx(1.9):
        pytest.fail("Unexpected result.")
    if trainer.updates != 1:
        pytest.fail("Unexpected result.")
    with pytest.raises(q.ResourceError, match="budget|schedule"):
        update()
    if not (trainer.updates == 1 and ledger.reserved == pytest.approx(1.9)):
        pytest.fail("Unexpected result.")


def test_automatic_quantum_cell_budget_is_portable_and_revalidates_cache(monkeypatch):
    from openqml.errors import ResourceError
    from openqml.ir import _serialization
    from openqml.qml.architecture import QuantumCellSpec

    monkeypatch.setattr(_serialization, "circuit_operation_budget", lambda limit=None: 200_000)
    spec = QuantumCellSpec(kind="hardware-efficient", num_qubits=2)
    cached = spec.compile()
    monkeypatch.setattr(_serialization, "circuit_operation_budget", lambda limit=None: 1)
    equivalent = QuantumCellSpec(kind="hardware-efficient", num_qubits=2)
    if equivalent.to_dict() != spec.to_dict() or spec.max_operations is not None:
        pytest.fail("Automatic budget must not make portable model identity host-specific.")
    with pytest.raises(ResourceError, match="Cached cell construction"):
        equivalent.compile()
    monkeypatch.setattr(_serialization, "circuit_operation_budget", lambda limit=None: 300_000)
    if equivalent.compile() is not cached:
        pytest.fail("Equivalent cells should reuse their compiled plan.")


def test_automatic_architecture_layout_and_fingerprint_do_not_depend_on_host_ram(monkeypatch):
    import openqml.compute.kernel as kernel

    # More than the old fixed one-million-parameter default, without materializing weights.
    monkeypatch.setattr(kernel, "_available_memory", lambda: 2 * 2**30)
    first = q.HybridArchitecture(
        1100,
        2,
        hidden_features=1024,
        depth=1,
        projection_policy="dense",
        quantum=q.QuantumCellSpec(kind="hardware-efficient", num_qubits=2),
    )
    if sum(__import__("math").prod(p.shape) for p in first.parameters) <= 1_000_000:
        pytest.fail("The test did not reach the previous architecture limit.")
    monkeypatch.setattr(kernel, "_available_memory", lambda: 2**29)
    second = q.HybridArchitecture.from_dict(first.to_dict())
    if second.fingerprint != first.fingerprint or second.max_memory_mb == first.max_memory_mb:
        pytest.fail("Portable model identity changed with available RAM.")
    if second.to_dict()["max_memory_mb"] is not None:
        pytest.fail("An automatically selected host budget leaked into the model schema.")
