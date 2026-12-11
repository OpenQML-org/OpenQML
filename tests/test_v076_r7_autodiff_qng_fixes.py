"""Regression tests for OpenQML v0.76.2 Round-7 autodiff, QNG, and Torch/JAX trainer fixes."""

from __future__ import annotations

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff import QuantumNaturalGradientOptimizer
from openqml.errors import ValidationError

# ---------------------------------------------------------------------------
# Defect 1: C Adjoint Tape Fast Path & QuantumMetricPlan._product finiteness
# ---------------------------------------------------------------------------


def test_c_adjoint_fast_path_rejects_nonfinite_derivatives():
    theta = oq.Parameter("theta")
    # Pure 1-qubit Ry circuit hits the C adjoint tape fast path.
    # At theta=0.0, each gate angle is 0.4 (finite), while d(angle)/d(theta) = 1.5e308,
    # so accumulating across 3 gates overflows float64 to inf.
    circuit = oq.Circuit(1)
    for _ in range(3):
        circuit = circuit.ry(1.5e308 * theta + 0.4, 0)
    obs = oq.PauliString("Z")
    with pytest.raises(ValidationError, match="finite"):
        oq.adjoint_vjp(circuit, [obs], {"theta": 0.0}, np.array([1.0]))


def test_quantum_metric_plan_rejects_nonfinite_matvec_and_matrix():
    theta = oq.Parameter("theta")
    circuit = oq.Circuit(1).ry(1e200 * theta + 0.3, 0)
    plan = oq.quantum_metric(circuit)

    with pytest.raises(ValidationError, match="finite"):
        plan.matvec({"theta": 0.0}, np.array([1.0]))

    with pytest.raises(ValidationError, match="finite"):
        plan.matrix({"theta": 0.0})


def test_quantum_metric_plan_rejects_overflowing_direction_vector():
    theta = oq.Parameter("theta")
    circuit = oq.Circuit(1).ry(1e10 * theta + 0.5, 0)
    plan = oq.quantum_metric(circuit)

    with pytest.raises(ValidationError, match="finite"):
        plan.matvec({"theta": 0.0}, np.array([1e308]))


# ---------------------------------------------------------------------------
# Defect 2: QuantumNaturalGradientOptimizer iterator `blocks` materialization
# ---------------------------------------------------------------------------


def test_qng_generator_blocks_matches_tuple_blocks_exactly():
    target = np.array([0.4, -0.3, 0.2, -0.5], dtype=np.float64)
    # Coupled 2x2 block-diagonal positive-definite metric
    metric = np.array(
        [
            [2.0, 0.8, 0.0, 0.0],
            [0.8, 1.5, 0.0, 0.0],
            [0.0, 0.0, 3.0, -0.9],
            [0.0, 0.0, -0.9, 1.2],
        ],
        dtype=np.float64,
    )

    def loss_fn(p: np.ndarray) -> float:
        d = p - target
        return float(0.5 * d @ metric @ d)

    def grad_fn(p: np.ndarray) -> np.ndarray:
        return metric @ (p - target)

    def metric_fn(_p: np.ndarray) -> np.ndarray:
        return metric

    init = np.array([1.2, 0.9, -0.7, 0.6], dtype=np.float64)
    opt_tuple = QuantumNaturalGradientOptimizer(
        metric_mode="block_diagonal",
        blocks=((0, 1), (2, 3)),
        lr=0.8,
        damping_init=1e-2,
    )
    opt_gen = QuantumNaturalGradientOptimizer(
        metric_mode="block_diagonal",
        blocks=((2 * i, 2 * i + 1) for i in range(2)),
        lr=0.8,
        damping_init=1e-2,
    )
    opt_nested_gen = QuantumNaturalGradientOptimizer(
        metric_mode="block_diagonal",
        blocks=((j for j in (2 * i, 2 * i + 1)) for i in range(2)),
        lr=0.8,
        damping_init=1e-2,
    )

    assert opt_gen.blocks == ((0, 1), (2, 3))
    assert opt_nested_gen.blocks == ((0, 1), (2, 3))

    res_tuple = opt_tuple.minimize(loss_fn, init, grad_fn=grad_fn, metric_fn=metric_fn, max_steps=6)
    res_gen = opt_gen.minimize(loss_fn, init, grad_fn=grad_fn, metric_fn=metric_fn, max_steps=6)
    res_nested = opt_nested_gen.minimize(
        loss_fn, init, grad_fn=grad_fn, metric_fn=metric_fn, max_steps=6
    )

    np.testing.assert_allclose(res_gen.params, res_tuple.params, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(res_nested.params, res_tuple.params, rtol=0.0, atol=1e-15)
    assert res_gen.loss == pytest.approx(res_tuple.loss, abs=1e-15)


@pytest.mark.parametrize(
    "bad_blocks",
    [
        (("not_int",) for _ in range(1)),
        (() for _ in range(0)),
        (() for _ in range(1)),
        ((True,) for _ in range(1)),
        123,
        [1, 2],
        "ab",
        ["ab"],
    ],
)
def test_qng_invalid_blocks_iterators_raise_validation_error(bad_blocks):
    with pytest.raises(ValidationError):
        QuantumNaturalGradientOptimizer(metric_mode="block_diagonal", blocks=bad_blocks)


# ---------------------------------------------------------------------------
# Defect 3: HybridQNM.zero_grad(set_to_none=False) on inactive quantum layers
# ---------------------------------------------------------------------------


def test_hybrid_qnm_zero_grad_false_skips_inactive_branch_and_still_catches_misuse():
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces._torch_optimizer import HybridQNM

    def make_quantum_layer():
        x = oq.Parameter("x")
        w = oq.Parameter("w")
        circuit = oq.Circuit(1).ry(x, 0).rx(w, 0)
        return oq.torch.QuantumLayer(
            circuit,
            input_parameters=("x",),
            weight_parameters=("w",),
            observables=[oq.PauliString("Z")],
            backend="torch",
        )

    class TwoBranchModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q1 = make_quantum_layer()
            self.q2 = make_quantum_layer()

        def forward(self, x, *, use_q2=True):
            out = self.q1(x)
            if use_q2:
                out = out + self.q2(x)
            return out

    torch.manual_seed(7)
    model = TwoBranchModel()
    optimizer = HybridQNM(model, lr=0.1)
    x = torch.tensor([[0.4], [-0.2]], dtype=torch.float64)

    # Step 1: both branches active, then zero_grad(set_to_none=False) leaves zero tensors on q2.
    loss = (model(x, use_q2=True) ** 2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)

    assert model.q2.weights.grad is not None
    assert not bool(model.q2.weights.grad.any())

    # Step 2: only q1 active; step() must update q1 and cleanly skip inactive q2.
    q1_before = model.q1.weights.detach().clone()
    q2_before = model.q2.weights.detach().clone()
    loss_q1 = ((model(x, use_q2=False) - 0.5) ** 2).mean()
    loss_q1.backward()
    optimizer.step()

    assert not torch.equal(model.q1.weights.detach(), q1_before)
    assert torch.equal(model.q2.weights.detach(), q2_before)

    # Genuine misuse: non-zero gradient with no captured forward inputs must still raise.
    optimizer.zero_grad(set_to_none=False)
    model.q2.weights.grad.fill_(1.0)
    with pytest.raises(ValidationError, match="No geometry inputs were captured"):
        optimizer.step()


# ---------------------------------------------------------------------------
# Defect 4: JAX NetworkTrainer.__init__ aligns active_depth with depth_schedule
# ---------------------------------------------------------------------------


def test_jax_network_trainer_aligns_active_depth_at_step_0_for_checkpoints(tmp_path):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    optax = pytest.importorskip("optax")

    plan = oq.HybridArchitecture(
        input_features=2,
        output_features=1,
        hidden_features=4,
        depth=3,
        quantum=oq.QuantumCellSpec(num_qubits=2),
        rematerialize=True,
    )
    # Build model at full depth (3), then attach a curriculum starting at depth 1.
    model = plan.build("jax", backend="jax", active_depth=3)
    assert model.active_depth == 3

    def loss(m, parameters, batch):
        return jnp.mean((m(parameters, batch[0]) - batch[1]) ** 2, axis=-1)

    schedule = oq.DepthSchedule(((0, 1), (2, 2), (4, 3)))
    trainer = model.trainer(
        optax.adamw(0.02, weight_decay=0.05),
        loss,
        key=jax.random.key(11),
        microbatch_size=2,
        depth_schedule=schedule,
    )

    assert trainer.updates == 0
    assert trainer.model.active_depth == schedule.depth_at(0) == 1

    ckpt = tmp_path / "step0_network.npz"
    trainer.save(ckpt)

    # Loading immediately into a fresh trainer must succeed and preserve active_depth == 1.
    restored = model.trainer(
        optax.adamw(0.02, weight_decay=0.05),
        loss,
        key=jax.random.key(99),
        microbatch_size=2,
        depth_schedule=schedule,
    )
    restored.load(ckpt)
    assert restored.updates == 0
    assert restored.model.active_depth == 1
    for name, value in trainer.parameters.items():
        np.testing.assert_array_equal(np.asarray(restored.parameters[name]), np.asarray(value))


# ---------------------------------------------------------------------------
# Defect 5: HybridTrainer scheduler validation & ReduceLROnPlateau support
# ---------------------------------------------------------------------------


def test_hybrid_trainer_supports_reduce_lr_on_plateau_and_checkpoints(tmp_path):
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces._torch_training import HybridTrainer

    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, threshold=1e-9
    )
    trainer = HybridTrainer(model, optimizer, microbatch_size=2, scheduler=scheduler)

    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)

    # Constant-loss objective triggers ReduceLROnPlateau LR reduction after patience steps.
    def plateau_loss(m, mb):
        return (m(mb) * 0.0 + 1.0).mean()

    initial_lr = optimizer.param_groups[0]["lr"]
    for _ in range(4):
        metrics = trainer.step(x, plateau_loss)
        assert not metrics["skipped"]
        assert metrics["loss"] == pytest.approx(1.0)

    assert trainer.updates == 4
    assert optimizer.param_groups[0]["lr"] < initial_lr

    ckpt = tmp_path / "plateau_trainer.pt"
    trainer.save(ckpt)

    model2 = torch.nn.Linear(2, 1, dtype=torch.float64)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt2, mode="min", factor=0.5, patience=1, threshold=1e-9
    )
    trainer2 = HybridTrainer(model2, opt2, microbatch_size=2, scheduler=sched2)
    trainer2.load(ckpt)
    assert trainer2.updates == 4
    assert opt2.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])


def test_hybrid_trainer_supports_standard_and_zero_arg_custom_schedulers():
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces._torch_training import HybridTrainer

    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    step_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    trainer = HybridTrainer(model, optimizer, microbatch_size=2, scheduler=step_lr)
    x = torch.tensor([[1.0, -1.0], [0.5, 0.5]], dtype=torch.float64)
    trainer.step(x, lambda m, mb: (m(mb) ** 2).mean())
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)

    calls = []

    class ZeroArgScheduler:
        def step(self):
            calls.append(1)

    model2 = torch.nn.Linear(2, 1, dtype=torch.float64)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    trainer2 = HybridTrainer(model2, opt2, microbatch_size=2, scheduler=ZeroArgScheduler())
    trainer2.step(x, lambda m, mb: (m(mb) ** 2).mean())
    assert calls == [1]


@pytest.mark.parametrize("bad_scheduler_kind", ["non_callable", "str", "required_arg"])
def test_hybrid_trainer_rejects_incompatible_schedulers_at_init(bad_scheduler_kind):
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces._torch_training import HybridTrainer

    class RequiresArgScheduler:
        def step(self, metric):
            return metric

    bad_map = {
        "non_callable": object(),
        "str": "not_a_scheduler",
        "required_arg": RequiresArgScheduler(),
    }
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValidationError):
        HybridTrainer(model, optimizer, scheduler=bad_map[bad_scheduler_kind])
