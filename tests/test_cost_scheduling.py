"""Synthetic quote/ledger contracts; these are not physical device measurements."""

import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np
import pytest

import openqml as q
from openqml import backends
from openqml.costs import check_cost, estimate_cost
from tests._comparison import arrays_close


class Device:
    def __init__(self, name, kind, *, calls=None, shots=100):
        self.name, self.shots = name, shots
        self.calls = [] if calls is None else calls
        self.capabilities = q.BackendCapabilities(
            device_type=kind,
            native_expectations=True,
            native_sampling=True,
            deterministic_expectations=kind != "QPU",
            exact_expectations=kind != "QPU",
        )

    def expectations_batch(self, circuits, observables, *, options):
        self.calls.append((len(circuits), self.shots))
        return q.expectations_batch(circuits, observables, backend="numpy", **options.__dict__)

    def with_shots(self, shots):
        result = copy(self)
        result.shots = shots
        return result

    def sample_batch(self, circuits, shots, *, options):
        self.calls.append((len(circuits), shots))
        return [{"0": shots} for _ in circuits]


@pytest.fixture
def devices(monkeypatch):
    devices = [Device("cost-qpu", "QPU"), Device("gpu", "GPU"), Device("cpu", "CPU")]
    for device in devices:
        monkeypatch.setitem(backends._REGISTRY, device.name, device)
    return devices


def profile(seconds, **kwargs):
    options = dict(queue_seconds=0, cost_per_second=0, noise_bias=0)
    options.update(kwargs)
    return q.ExecutionProfile(seconds, relative_uncertainty=0, shots=100, **options)


def test_async_and_state_batches_reserve_the_current_quote(monkeypatch, devices):
    device = devices[0]

    def call(*args, **kwargs):
        pytest.fail("Submission must pass the budget check first.")

    monkeypatch.setattr(device, "submit_samples", call, raising=False)
    monkeypatch.setattr(device, "submit_expectations", call, raising=False)
    monkeypatch.setattr(device, "run_batch", call, raising=False)
    monkeypatch.setattr(device, "run", call, raising=False)
    ledger = q.BudgetLedger(1)
    fees = [0.1]
    rates = {device.name: lambda _: profile(1, cost_per_job=fees[0])}
    scheduler = q.CostAwareBackend(profiles=rates, ledger=ledger)
    circuits = (q.Circuit(1),)
    obs = (q.PauliString("Z"),)
    route = scheduler.plan(circuits, observables=obs, only_backend=device.name)
    observed = route._backend
    fees[0] = 2
    for submit, args in (
        (observed.submit_samples, (circuits, 100)),
        (observed.submit_expectations, (circuits, obs)),
        (observed.run_batch, (circuits,)),
    ):
        with pytest.raises(q.ResourceError, match="[Bb]udget"):
            submit(*args)
    if ledger.reserved != 0 or device.calls:
        pytest.fail("Rejected operations must leave the ledger and provider untouched.")


def test_unsubmitted_work_releases_its_quote_but_unknown_submission_keeps_it(monkeypatch, devices):
    qpu = devices[0]
    ledger = q.BudgetLedger(2)
    backend = q.CostAwareBackend(profiles={qpu.name: profile(1, cost_per_second=1)}, ledger=ledger)
    circuit = q.Circuit(1)

    def fail(*args, **kwargs):
        raise q.BackendUnavailableError("No submission")

    monkeypatch.setattr(qpu, "sample_batch", fail)
    with pytest.raises(q.BackendUnavailableError):
        q.sample(circuit, 100, backend=backend)
    if ledger.reserved != 0:
        pytest.fail("Unexpected result.")

    def unknown(*args, **kwargs):
        raise q.BackendJobError("Unknown submission state", stage="submission")

    monkeypatch.setattr(qpu, "sample_batch", unknown)
    with pytest.raises(q.BackendJobError):
        q.sample(circuit, 100, backend=backend)
    if ledger.reserved != 1:
        pytest.fail("Unexpected result.")


def test_whole_training_queue_cost_noise_and_gradient_counts_change_the_route(devices):
    circuit, obs = q.Circuit(1).ry(0.4, 0), (q.PauliString("Z"),)
    work = q.TrainingWorkload(batch_size=8, steps=10, gradient_evaluations=6)
    profiles = {
        "cost-qpu": profile(0.01, queue_seconds=100, max_batch_size=2),
        "gpu": profile(0.1),
        "cpu": profile(1),
    }
    scheduler = q.CostAwareBackend(profiles=profiles, workload=work)
    route = scheduler.plan(circuit, observables=obs)
    if not (route.backend == "gpu" and not any(d.calls for d in devices)):
        pytest.fail("Unexpected result.")
    gpu = next(c for c in route.candidates if c.backend == "gpu")
    if gpu.estimate["circuit_evaluations"] != 560:
        pytest.fail("Unexpected result.")
    if gpu.estimate["seconds"] != pytest.approx(56):
        pytest.fail("Unexpected result.")
    if q.expectations(circuit, obs, backend=scheduler)[0] != pytest.approx(np.cos(0.4)):
        pytest.fail("Unexpected result.")
    if devices[1].calls != [(1, 100)]:
        pytest.fail("Unexpected result.")
    profiles["cost-qpu"] = profile(0.01, cost_per_shot=0.01)
    if not (
        q.CostAwareBackend(profiles=profiles, workload=work).plan(circuit, observables=obs).device
        == "QPU"
    ):
        pytest.fail("Unexpected result.")
    limited = q.CostAwareBackend(
        profiles=profiles, workload=work, policy=q.SchedulingPolicy(max_cost=1)
    )
    if limited.plan(circuit, observables=obs).device != "GPU":
        pytest.fail("Unexpected result.")
    profiles["cost-qpu"] = profile(0.001, noise_bias=0.2)
    quality = q.CostAwareBackend(profiles=profiles, policy=q.SchedulingPolicy(max_rmse=0.1))
    if quality.plan(circuit, observables=obs).device != "GPU":
        pytest.fail("Unexpected result.")


def test_unquoted_qpu_is_not_treated_as_free_or_fast(devices, monkeypatch):
    scheduler = q.CostAwareBackend()
    monkeypatch.setitem(backends._REGISTRY, "auto", scheduler)
    c, obs = q.Circuit(1), (q.PauliString("Z"),)
    plan = scheduler.plan(c, observables=obs)
    if not (plan.device == "GPU" and plan.decision == "unprofiled_local_fallback"):
        pytest.fail("Unexpected result.")
    if plan.candidates[0].eligible is not False:
        pytest.fail("Unexpected result.")
    if q.PriorityBackend().plan(c, observables=obs).device != "QPU":
        pytest.fail("Unexpected result.")
    strict = q.CostAwareBackend(policy=q.SchedulingPolicy(require_profiles=True))
    with pytest.raises(q.ResourceError, match="No cost/quality-feasible"):
        strict.plan(c, observables=obs)
    if any(d.calls for d in devices):
        pytest.fail("Unexpected result.")


def test_shot_allocation_is_applied_and_noise_bias_is_not_fixed_by_shots(devices):
    calls = []

    def quote(request):
        calls.append(request)
        return profile(0.001, noise_bias=0.03, cost_per_shot=0.001)

    scheduler = q.CostAwareBackend(
        profiles={"cost-qpu": quote}, policy=q.SchedulingPolicy(max_rmse=0.05)
    )
    c, obs = q.Circuit(1), (q.PauliString("Z", 2),)
    with pytest.raises(q.ResourceError):
        scheduler.plan(c, observables=obs)
    obs = (q.PauliString("Z"),)
    plan = scheduler.plan(c, observables=obs)
    expected = 625  # 1 / (.05**2 - .03**2)
    if next(v for v in plan.candidates if v.backend == "cost-qpu").estimate["shots"] not in (
        expected,
        expected + 1,
    ):
        pytest.fail("Unexpected result.")
    q.expectations(c, obs, backend=scheduler)
    if devices[0].calls[-1][1] not in (expected, expected + 1):
        pytest.fail("Unexpected result.")
    if calls[-1].shots not in (expected, expected + 1):
        pytest.fail("Unexpected result.")


def test_sampling_uses_actual_requested_shots_in_forecast_and_submission(devices):
    scheduler = q.CostAwareBackend(profiles={"cost-qpu": profile(0.01, cost_per_shot=0.1)})
    plan = scheduler.plan(q.Circuit(1), task="sampling", shots=13)
    estimate = next(c for c in plan.candidates if c.backend == "cost-qpu").estimate
    if not (estimate["physical_shots"] == 13 and estimate["cost"] == pytest.approx(1.3)):
        pytest.fail("Unexpected result.")
    if q.sample(q.Circuit(1), 13, backend=scheduler) != {"0": 13}:
        pytest.fail("Unexpected result.")
    if devices[0].calls != [(1, 13)]:
        pytest.fail("Unexpected result.")


def test_completed_job_preserves_result_across_quote_expiry(devices, monkeypatch):
    qpu = devices[0]
    ledger = q.BudgetLedger(2)
    quote = profile(1, cost_per_second=1, observed_at=1000, valid_for_seconds=1)
    original = q.ExecutionProfile.check_fresh
    times = [1000]
    monkeypatch.setattr(q.ExecutionProfile, "check_fresh", lambda self: original(self, times[0]))
    sample_batch = qpu.sample_batch

    def sample_and_expire(*args, **kwargs):
        result = sample_batch(*args, **kwargs)
        times[0] += 2
        return result

    monkeypatch.setattr(qpu, "sample_batch", sample_and_expire)
    scheduler = q.CostAwareBackend(profiles={qpu.name: quote}, ledger=ledger)
    if q.sample(q.Circuit(1), 100, backend=scheduler) != {"0": 100}:
        pytest.fail("Unexpected result.")
    if ledger.reserved != 1:
        pytest.fail("Unexpected result.")
    if qpu.calls != [(1, 100)]:
        pytest.fail("Unexpected result.")


def test_hybrid_network_accounts_for_local_forward_cost(devices):
    torch = pytest.importorskip("torch")
    ledger = q.BudgetLedger(5)
    cpu = devices[-1]
    runtime = q.CostAwareBackend(profiles={cpu.name: profile(1, cost_per_second=1)}, ledger=ledger)
    architecture = q.HybridArchitecture(2, 1, depth=1, hidden_features=4)
    model = architecture.build("torch", backend=runtime)
    if ledger.reserved != 0:
        pytest.fail("Unexpected result.")
    for _ in range(2):
        if model(torch.zeros(2, 2)).shape != (2, 1):
            pytest.fail("Unexpected result.")
    if ledger.reserved != 4:
        pytest.fail("Unexpected result.")
    with pytest.raises(q.ResourceError):
        model(torch.zeros(2, 2))
    if not (ledger.reserved == 4 and not cpu.calls):
        pytest.fail("Unexpected result.")


def test_profile_expiry_and_forecast_uncertainty_are_admission_constraints(devices):
    expired = profile(0.01, observed_at=time.time() - 100, valid_for_seconds=1)
    scheduler = q.CostAwareBackend(profiles={"cost-qpu": expired})
    with pytest.raises(q.ResourceError, match="stale"):
        q.CostAwareBackend(
            profiles={"cost-qpu": expired}, policy=q.SchedulingPolicy(require_profiles=True)
        ).plan(q.Circuit(1))
    if scheduler.plan(q.Circuit(1)).device == "QPU":
        pytest.fail("Unexpected result.")
    request = q.SchedulingRequest(
        (q.Circuit(1),),
        (),
        "expectations",
        q.ExecutionOptions(),
        q.TrainingWorkload(batch_size=5, steps=3, gradient_evaluations=2),
    )
    quote = q.ExecutionProfile(
        1, max_batch_size=2, concurrency=2, queue_seconds=10, relative_uncertainty=0.5
    )
    cost = estimate_cost(quote, request, q.SchedulingPolicy(), exact=True)
    if cost.provider_jobs != 24:
        pytest.fail("Unexpected result.")  # 3 + 5 jobs per sequential optimizer step
    if cost.seconds != 3 * (23 + 36):
        pytest.fail("Unexpected result.")  # (2 waves + 3 rows) + (3 waves + 6 rows)
    if cost.upper_seconds != 2 * cost.seconds:
        pytest.fail("Unexpected result.")
    with pytest.raises(q.ResourceError, match="max_seconds"):
        check_cost(cost, q.SchedulingPolicy(max_seconds=cost.seconds))


def test_shift_workload_counts_occurrences_and_controlled_gate_recipes():
    x = q.Parameter("x")
    circuit = q.Circuit(2).ry(x, 0).crx(x, 0, 1).rz(x * 2, 1)
    plan = q.ShiftPlan(circuit, (q.PauliString("ZZ"),), backend="numpy")
    work = q.TrainingWorkload.parameter_shift(circuit, plan.observables, steps=12)
    if not (plan.occurrence_count == 3 and plan.shift_evaluations == 8):
        pytest.fail("Unexpected result.")
    if not (work.gradient_evaluations == 8 and work.steps == 12):
        pytest.fail("Unexpected result.")


def test_microbatch_phases_keep_primal_and_gradient_chunk_limits_separate():
    request = q.SchedulingRequest(
        (q.Circuit(1),),
        (q.PauliString("Z"),),
        "expectations",
        q.ExecutionOptions(),
        q.TrainingWorkload(
            batch_size=5,
            steps=2,
            gradient_evaluations=10,
            microbatch_size=2,
            gradient_chunk_size=64,
        ),
    )
    cost = estimate_cost(
        profile(0.01, cost_per_job=1, queue_seconds=3), request, q.SchedulingPolicy()
    )
    # Three microbatches each submit one primal and one gradient job per step.
    if not (cost.provider_jobs == 12 and cost.cost == 12):
        pytest.fail("Unexpected result.")
    if cost.circuit_evaluations != 110:
        pytest.fail("Unexpected result.")
    if cost.seconds != pytest.approx(36 + 1.1):
        pytest.fail("Unexpected result.")


def test_profile_batch_limit_and_readout_groups_match_actual_submissions(devices):
    device = devices[0]
    scheduler = q.CostAwareBackend(
        profiles={device.name: profile(0.01, max_batch_size=2, concurrency=2, cost_per_job=1)}
    )
    x = q.Parameter("x")
    circuit, obs = (
        q.Circuit(1).ry(x, 0),
        (q.PauliString("X"), q.PauliString("Y"), q.PauliString("Z")),
    )
    values = np.arange(5) * 0.2
    actual = q.expectations_batch(circuit, obs, [{"x": v} for v in values], backend=scheduler)
    if not arrays_close(actual[:, 0], np.sin(values), atol=1e-14):
        pytest.fail("Numerical results differ.")
    if not arrays_close(actual[:, 2], np.cos(values), atol=1e-14):
        pytest.fail("Numerical results differ.")
    if sorted(n for n, _ in device.calls) != [1, 2, 2]:
        pytest.fail("Unexpected result.")
    quote = scheduler.plan([circuit] * 5, observables=obs)
    estimate = next(c.estimate for c in quote.candidates if c.backend == device.name)
    if not (estimate["provider_jobs"] == 3 and estimate["physical_shots"] == 1500):
        pytest.fail("Unexpected result.")


def test_numpy_scalar_profiles_are_json_serializable(devices):
    import json

    scheduler = q.CostAwareBackend(
        profiles={devices[0].name: profile(np.float32(0.01), max_batch_size=np.int64(2))},
        workload=q.TrainingWorkload(steps=np.int64(3)),
    )
    json.dumps(scheduler.plan(q.Circuit(1), observables=(q.PauliString("Z"),)).to_dict())


def test_feedback_is_bounded_and_can_deprioritize_a_slow_device(devices):
    profiles = {"cost-qpu": profile(0.1), "gpu": profile(0.2)}
    feedback = q.ExecutionFeedback(capacity=2, window=3)
    scheduler = q.CostAwareBackend(profiles=profiles, feedback=feedback)
    c, obs = q.Circuit(1), (q.PauliString("Z"),)
    if scheduler.plan(c, observables=obs).device != "QPU":
        pytest.fail("Unexpected result.")
    from openqml.runtime import _feedback_key

    request = q.SchedulingRequest(
        (c,), obs, "expectations", q.ExecutionOptions(), q.TrainingWorkload()
    )
    key = (*_feedback_key(devices[0], request, 100), "declared")
    for _ in range(5):
        feedback.observe(key, 0.1, 2)
    if feedback.correction(key) != (20, 20, 3):
        pytest.fail("Unexpected result.")
    if scheduler.plan(c, observables=obs).device != "GPU":
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("joint, seconds, jobs", [(False, 60, 4), (True, 40, 2)])
def test_explicit_batches_quote_only_their_own_rows_and_phases(devices, joint, seconds, jobs):
    gpu = devices[1]
    scheduler = q.CostAwareBackend(
        profiles={gpu.name: profile(1, queue_seconds=10)},
        workload=q.TrainingWorkload(
            execution_batches=(5, 5), gradient_evaluations=1, joint_primal_gradient=joint
        ),
    )
    plan = scheduler.plan([q.Circuit(1)] * 10, observables=(q.PauliString("Z"),))
    estimate = next(c.estimate for c in plan.candidates if c.backend == gpu.name)
    if estimate["seconds"] != seconds:
        pytest.fail("Unexpected result.")
    if estimate["provider_jobs"] != jobs:
        pytest.fail("Unexpected result.")
    if estimate["circuit_evaluations"] != 20:
        pytest.fail("Unexpected result.")


def test_unattainable_shot_precision_returns_a_resource_error():
    request = q.SchedulingRequest(
        (q.Circuit(1),), (q.PauliString("Z"),), "expectations", None, q.TrainingWorkload()
    )
    with pytest.raises(q.ResourceError, match="shot range"):
        estimate_cost(
            profile(1), request, q.SchedulingPolicy(max_rmse=1e-160), adjustable_shots=True
        )


def test_spending_reservations_are_atomic_and_failed_calls_are_not_retried(devices):
    ledger = q.BudgetLedger(1)

    def reserve(_):
        try:
            ledger.reserve(0.25)
            return True
        except q.ResourceError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        if sum(pool.map(reserve, range(16))) != 4:
            pytest.fail("Unexpected result.")
    if ledger.reserved != 1:
        pytest.fail("Unexpected result.")
    ledger = q.BudgetLedger(2)
    scheduler = q.CostAwareBackend(
        profiles={"cost-qpu": profile(0.01, cost_per_job=1)}, ledger=ledger
    )

    def fail(*args, **kwargs):
        raise q.BackendError("Provider accepted and failed")

    devices[0].expectations_batch = fail
    with pytest.raises(q.BackendError, match="accepted and failed"):
        q.expectations(q.Circuit(1), (q.PauliString("Z"),), backend=scheduler)
    if not (ledger.reserved == 1 and devices[1].calls == []):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "kwargs",
    (
        {"queue_seconds": -1},
        {"relative_uncertainty": float("nan")},
        {"shots": 0},
        {"concurrency": 0},
        {"mitigation_overhead": 0.5},
    ),
)
def test_invalid_profiles_reject_before_execution(kwargs):
    with pytest.raises(q.ValidationError):
        q.ExecutionProfile(0.1, **kwargs)
