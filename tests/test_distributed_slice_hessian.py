"""Real Gloo verification of differentiable slice collective adjoints."""

import sys
from datetime import timedelta
from pathlib import Path

import pytest

from openqml import Circuit, Parameter, PauliString
from openqml.compute._contraction import TensorNetworkPlan
from openqml.compute._distributed import DistributedTensorPlan, Interconnect, _slice_collectives


def test_paired_collective_autograd_without_process_group():
    # A one-rank algebra test, not a distributed hardware test.
    torch = pytest.importorskip("torch")
    replicate, reduce = _slice_collectives()
    x = torch.tensor([0.2, -0.4], dtype=torch.float64, requires_grad=True)
    (local,) = replicate.apply((), x)
    value = reduce.apply(local.sin(), ())
    (first,) = torch.autograd.grad(value.square().sum(), (x,), create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), (x,))
    torch.testing.assert_close(second, 2 * (2 * x).cos())


def _worker(rank, size, directory):
    import torch
    from torch import distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "init").as_uri(),
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2) if size == 4 else (size,))
        x, y = Parameter("x"), Parameter("y")
        circuit = Circuit(4).ry(x, 0).rx(y, 1).cx(0, 1).ry(x * y, 2).cx(2, 3).rxx(x + y, 1, 2)
        for remat in (False, True):
            for max_slices in (1, 16):
                # With one unsliced graph some ranks are idle. This is
                # especially important for differentiable reductions.
                obs = (
                    (PauliString("ZIII"),)
                    if max_slices == 1
                    else (PauliString("ZIII"), PauliString("IXXI"), PauliString("ZZII"))
                )
                plan = DistributedTensorPlan(
                    circuit,
                    obs,
                    size,
                    Interconnect(1e10, 1e11, 1e13, 0),
                    max_memory_mb=64,
                    strategy="slices",
                    rematerialize=remat,
                    tensor_options={"max_slices": max_slices},
                    slices_per_rank=2,
                )
                local = TensorNetworkPlan(circuit, obs, max_memory_mb=64, max_slices=max_slices)
                if max_slices == 1:
                    assert 0 in plan.to_dict()["task_counts"]

                def calculate(p, distributed):
                    a = torch.tensor([0.19, 0.33], dtype=torch.float64, requires_grad=True)
                    b = torch.tensor(-0.21, dtype=torch.float64, requires_grad=True)
                    values = {"x": a, "y": b}
                    result = (
                        p.evaluate(values, mesh=mesh, like=a)
                        if distributed
                        else p.evaluate(values, backend="torch", like=a)
                    )
                    # Nonlinear loss including inter-row coupling. Its
                    # second derivative needs both adjoint collectives.
                    loss = (
                        result.square().sum() + 0.31 * result[..., 0].sum() * result[..., -1].sum()
                    )
                    first = torch.autograd.grad(loss, (a, b), create_graph=True)
                    direction = (first[0] * torch.tensor([0.43, -0.12])).sum() - 0.28 * first[1]
                    hv = torch.autograd.grad(direction, (a, b), retain_graph=True)
                    # Full Hessian over both the batched and shared parameter.
                    rows = []
                    for g in torch.cat((first[0], first[1].reshape(1))):
                        h = torch.autograd.grad(g, (a, b), retain_graph=True)
                        rows.append(torch.cat((h[0], h[1].reshape(1))))
                    return (result, *first, *hv, torch.stack(rows))

                for actual, expected in zip(
                    calculate(plan, True), calculate(local, False), strict=True
                ):
                    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Gloo integration")
@pytest.mark.parametrize("size", (2, 3, 4))
def test_real_gloo_slice_hessian(tmp_path, size):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    torch.multiprocessing.spawn(_worker, args=(size, str(tmp_path)), nprocs=size, join=True)
