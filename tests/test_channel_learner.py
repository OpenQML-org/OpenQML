"""Input-dependent memory, whole-output measurements and the installed data interface."""

import itertools
import json

import numpy as np
import pytest

import openqml as oq
from openqml.cli import main
from openqml.quantumai._channel_backend import PathObjective
from openqml.quantumai.channel_learner import _objective, _phases


def test_record_training_depends_on_last_input_bit_and_reloads(tmp_path):
    prefix = "".join(chr(i) for i in range(256, 269))
    x = [prefix + str(i) for i in range(2)]
    y = [chr(300 + i) for i in range(2)]
    records = tmp_path / "observations.jsonl"
    records.write_text(
        "\n".join(json.dumps(dict(source=s, label=t)) for s, t in zip(x, y, strict=True)),
        encoding="utf8",
    )
    model = oq.QuantumChannelLearner(4, task="classification", backend="cpu", seed=19)
    report = model.fit_records(records, features="source", target="label", iterations=24)
    assert report.loss_history[-1] < report.loss_history[0]
    assert [model.predict(v) for v in x] == y
    assert sum(model.predict_proba("🧩").values()) == pytest.approx(1.0)
    u, v = model.weight_states
    assert np.linalg.norm(u) == pytest.approx(1.0)
    assert np.linalg.norm(v) == pytest.approx(1.0)
    np.testing.assert_allclose(4 * sum(k @ k.conj().T for k in v), np.eye(4), atol=1e-12)
    path = model.save_quantum_weights(tmp_path / "state")
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"metadata", "states"}
        assert prefix not in str(data["metadata"])
        w = data["states"]
        meta = data["metadata"]
    other = oq.QuantumChannelLearner.load_quantum_weights(path, backend="cpu")
    assert other.predict_proba(x[0]) == pytest.approx(model.predict_proba(x[0]))
    other.fit([x[0]], ["new"], iterations=1)
    assert other.output_symbols == (*model.output_symbols, "new")
    w[0] *= 0.5
    np.savez(path, states=w, metadata=meta)
    with pytest.raises(oq.ValidationError):
        oq.QuantumChannelLearner.load_quantum_weights(path, backend="cpu")


def test_complete_sequence_measurement_matches_direct_born_contraction():
    model = oq.QuantumChannelLearner(3, task="sequence", backend="cpu", seed=21)
    xs = [[0.1, -0.2], [0.1, 0.7], [0.0, 1.0]]
    targets = [chr(45 + i) * (i + 1) for i in range(2)] + [""]
    report = model.fit(xs, targets, iterations=6)
    assert report.output_steps == 2 and report.loss_history[-1] < report.loss_history[0]
    assert -np.mean(
        [np.log(model.probability(v, t)) for v, t in zip(xs, targets, strict=True)]
    ) == pytest.approx(report.loss_history[-1], abs=1e-10)
    cases = [
        "".join(t) for n in range(3) for t in itertools.product(model.output_symbols, repeat=n)
    ]
    assert sum(model.probability(xs[0], s) for s in cases) == pytest.approx(1.0)
    assert model.generate(xs[0], seed=123) in cases
    joint = model.condition(xs[0])
    state = np.ones((1, 1), complex)
    for site in joint.sites:
        state = (state @ site.reshape(site.shape[0], -1)).reshape(-1, site.shape[-1])
    probs = (np.abs(state) ** 2).reshape(4, 4, -1).sum(axis=2)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0].sum() == pytest.approx(model.probability(xs[0], ""))
    assert probs[1, 2] == pytest.approx(model.probability(xs[0], "".join(model.output_symbols)))
    assert model.condition(xs[0], output_steps=7).output_wires == tuple(range(14))


def test_numeric_archive_csv_and_iterable_are_equivalent(tmp_path, capsys):
    x = np.random.default_rng(25).normal(size=(5, 3))
    y = np.arange(len(x)) % 2
    np.savez(tmp_path / "input.npz", matrix=x, group=y)
    csv = tmp_path / "input.csv"
    np.savetxt(
        csv,
        np.column_stack([x, y]),
        delimiter=",",
        header="a,b,c,group",
        comments="",
        fmt=["%.18e"] * 3 + ["%d"],
    )
    kwargs = dict(task="classification", backend="cpu", seed=32)
    first = oq.QuantumChannelLearner(3, **kwargs)
    first.fit_records(tmp_path / "input.npz", features="matrix", target="group", iterations=2)
    second = oq.QuantumChannelLearner(3, **kwargs)
    values = ({"v": a, "z": b} for a, b in zip(x, y, strict=True))
    second.fit_records(values, features="v", target="z", iterations=2)
    args = [
        "quantumai",
        "train",
        str(csv),
        str(tmp_path / "learned"),
        "--features",
        "a",
        "b",
        "c",
        "--target",
        "group",
        "--task",
        "classification",
        "--iterations",
        "2",
        "--memory-dim",
        "3",
        "--seed",
        "32",
        "--backend",
        "cpu",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == len(x)
    third = oq.QuantumChannelLearner.load_quantum_weights(result["checkpoint"], backend="cpu")
    for current in (second, third):
        assert current.predict_proba(x[0]) == pytest.approx(first.predict_proba(x[0]))
    assert (
        main(
            [
                "quantumai",
                "predict",
                result["checkpoint"],
                "--backend",
                "cpu",
                "--vector",
                *map(str, x[0]),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == first.predict(x[0])
    assert main(args) == 2


def test_failed_fit_does_not_replace_existing_states(tmp_path):
    model = oq.QuantumChannelLearner(3, task="classification", seed=7, backend="cpu")
    model.fit([[1], [2]], ["x", "y"], iterations=2)
    before = model.weight_states
    for data in ([], [{"v": [np.inf], "t": "z"}], [{"v": [0.1]}], [{"v": "text", "t": "z"}]):
        with pytest.raises(oq.ValidationError):
            model.fit_records(data, features="v", target="t", iterations=3)
    for a, b in zip(before, model.weight_states, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(oq.ResourceError):
        oq.QuantumChannelLearner(100_000, task="sequence", backend="cpu", max_memory_mb=1).fit(
            [[0.1]], ["x"], iterations=1
        )
    with pytest.raises(ValueError):
        model.fit([[1]], ["x", "y"], iterations=2)


def test_polar_memory_gradient_through_repeated_input_and_output_blocks():
    d = 3
    rng = np.random.default_rng(173)

    def sample():
        return rng.normal(size=(4, d, d)) + 1j * rng.normal(size=(4, d, d))

    raw = sample()
    dz = sample()
    phases = _phases(np.array([0.1, 0.6]), d)
    batch = PathObjective([np.array([1, 0, 1, 2, 2]), np.array([0, 1, 4])], None, 2**22, d, 5)
    loss, g = _objective(raw, [(phases, batch)])
    assert np.isfinite(loss)
    step = 1e-6

    def val(h):
        return _objective(raw + h * dz, [(phases, batch)])[0]

    assert (val(step) - val(-step)) / (2 * step) == pytest.approx(np.vdot(g, dz).real, abs=1e-7)


@pytest.mark.parametrize("task", ["classification", "sequence"])
def test_streamed_batches_match_full_gradient_and_reject_changed_data(task, tmp_path):
    rng = np.random.default_rng(42)
    xs = rng.normal(size=(13, 7))
    ys = [chr(256 + i % 3) * (1 + i % 2) for i in range(len(xs))]
    rows = [{"v": x.tolist(), "t": y} for x, y in zip(xs, ys, strict=True)]
    data = tmp_path / "rows.ndjson"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    kwargs = dict(task=task, backend="cpu", seed=39)
    full = oq.QuantumChannelLearner(3, **kwargs)
    reference = full.fit(xs, ys, iterations=4)
    for source in (data, lambda: iter(rows)):
        streamed = oq.QuantumChannelLearner(3, **kwargs)
        report = streamed.fit_records(source, features="v", target="t", iterations=4, batch_size=4)
        assert report.samples == len(rows)
        assert report.loss_history == pytest.approx(reference.loss_history, abs=1e-9)
        for a, b in zip(full.weight_states, streamed.weight_states, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)
    original = full.weight_states
    passes = iter([rows, rows[::-1]])
    with pytest.raises(oq.ValidationError, match="same records"):
        full.fit_records(lambda: next(passes), features="v", target="t", iterations=2, batch_size=3)
    for a, b in zip(original, full.weight_states, strict=True):
        np.testing.assert_array_equal(a, b)


def test_cli_can_continue_from_a_checkpoint_under_a_batch_budget(tmp_path, capsys):
    x = np.random.default_rng(23).normal(size=(128, 6))
    y = np.arange(len(x)) % 2
    with pytest.raises(oq.ResourceError):
        oq.QuantumChannelLearner(4, task="classification", backend="cpu", max_memory_mb=1).fit(
            x, y, iterations=2
        )
    file = tmp_path / "records.csv"
    np.savetxt(
        file,
        np.column_stack([x, y]),
        delimiter=",",
        header="a,b,c,d,e,f,t",
        comments="",
        fmt=["%g"] * 6 + ["%d"],
    )
    args = ["quantumai", "train", str(file)]
    training = [
        "--features",
        *"abcdef",
        "--target",
        "t",
        "--batch-size",
        "11",
        "--memory-mb",
        "1",
        "--backend",
        "cpu",
        "--seed",
        "19",
        "--iterations",
        "2",
    ]
    first = tmp_path / "one.npz"
    second = tmp_path / "two.npz"
    assert (
        main([*args, str(first), *training, "--task", "classification", "--memory-dim", "4"]) == 0
    )
    initial = json.loads(capsys.readouterr().out)
    old = first.read_bytes()
    assert main([*args, str(second), *training, "--resume", str(first)]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert old == first.read_bytes() and second.is_file()
    assert resumed["initial_loss"] == pytest.approx(initial["loss"])
    assert resumed["loss"] < resumed["initial_loss"]
    assert (
        main(
            [*args, str(second), *training, "--resume", str(first), "--force", "--task", "sequence"]
        )
        == 2
    )


def test_training_archive_budgets_only_selected_fields(tmp_path):
    archive = tmp_path / "fields.npz"
    data = np.random.default_rng(32).normal(size=(4, 3))
    np.savez_compressed(archive, v=data, t=np.arange(4) % 2, unused=np.zeros(2**18))
    model = oq.QuantumChannelLearner(
        3, task="classification", seed=3, backend="cpu", max_memory_mb=1
    )
    result = model.fit_records(archive, features="v", target="t", iterations=2)
    assert result.samples == len(data)
    with pytest.raises(oq.ValidationError):
        model.fit_records(archive, features="v", target="absent", iterations=2)


def test_channel_backend_selection_uses_requested_nvidia_device(monkeypatch):
    torch = pytest.importorskip("torch")
    from openqml.errors import BackendError, ValidationError
    from openqml.quantumai import _channel_backend
    from openqml.quantumai._channel_backend import resolve_device

    # Exercise the selection contract independently of the optional kernel
    # dependency. Device execution has a separate real-kernel test.
    monkeypatch.setattr(_channel_backend, "import_module", lambda *args: None)
    seen = []
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def capability(device):
        seen.append(device.index)
        return (7, 5) if device.index == 0 else (8, 0)

    def forbidden(*args, **kwargs):
        pytest.fail("Device discovery must not change the active device.")

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "set_device", forbidden)
    assert resolve_device("cuda:1") == torch.device("cuda", 1)
    assert seen == [1]
    with pytest.raises(BackendError):
        resolve_device("cuda:0")
    assert resolve_device("auto") == torch.device("cuda", 1)
    assert seen == [1, 0, 0, 1]
    for invalid in ("cuda:2", "cuda:99999999999999999"):
        with pytest.raises(BackendError, match="not visible"):
            resolve_device(invalid)
    for invalid in ("cuda:-1", "cuda:", "auto:1", "xpu:0", None):
        with pytest.raises(ValidationError):
            resolve_device(invalid)

    def missing_kernel(*args):
        raise ImportError("optional transfer kernel unavailable")

    monkeypatch.setattr(_channel_backend, "import_module", missing_kernel)
    assert resolve_device("auto") is None
    with pytest.raises(BackendError, match="Install openqml"):
        resolve_device("cuda:1")
    monkeypatch.setattr(torch.version, "cuda", None)
    assert resolve_device("auto") is None
    with pytest.raises(BackendError):
        resolve_device("cuda:1")
