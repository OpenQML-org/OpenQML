"""Portable high-level prediction and optimizer/shuffle continuation contracts."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, arrays_equal

pytestmark = pytest.mark.usefixtures("release_compilations")


def _framework(framework):
    pytest.importorskip("torch" if framework == "torch" else "jax")
    if framework != "torch":
        pytest.importorskip("optax")
    if framework == "flax":
        pytest.importorskip("flax")


def test_model_archive_keeps_bfloat16_tensor_bits(tmp_path):
    torch = pytest.importorskip("torch")
    from openqml.qml._checkpoint import _restore_tree, _tensor_tree

    values = torch.tensor([0.1, -0.2, 48.0, 0.0], dtype=torch.bfloat16)[::2]
    arrays = []
    tree = _tensor_tree({"value": values, "scalar": values[0]}, arrays)
    path = tmp_path / "weights.npz"
    np.savez(path, **{f"array_{i}": value for i, value in enumerate(arrays)})
    with np.load(path, allow_pickle=False) as archive:
        loaded = _restore_tree(tree, archive, set())
    for key, expected in (("value", values), ("scalar", values[0])):
        actual = loaded[key]
        if actual.dtype != torch.bfloat16 or not torch.equal(actual, expected):
            pytest.fail("Training archive changed a bfloat16 tensor.")


@pytest.mark.parametrize("dtype", ["bfloat16", "float64"])
def test_model_load_keeps_parameter_dtypes_and_numpy_predictions(tmp_path, dtype):
    torch = pytest.importorskip("torch")
    inputs = [[0.1, 0.2], [0.2, -0.1]]
    model = oq.Model(backend="torch", device="cpu", hidden_features=4, depth=1)
    model.fit(inputs, [0.1, 0.2])
    model.module.to(getattr(torch, dtype))
    if dtype == "float64":
        with torch.no_grad():
            model.module.values["stem_weight"].add_(1e-12)
    expected = model.predict(inputs)
    restored = oq.Model.load(model.save(tmp_path / "model.oqm"), backend="torch", device="cpu")
    for name, parameter in model.module.values.items():
        loaded = restored.module.values[name]
        if loaded.dtype != parameter.dtype or not torch.equal(loaded, parameter):
            pytest.fail("Loading changed the saved parameter precision.")
    if not arrays_equal(restored.predict(inputs), expected):
        pytest.fail("Loading changed the prediction.")


def test_concurrent_predictions_keep_the_model_in_evaluation_mode():
    pytest.importorskip("torch")
    model = oq.Model(backend="torch", hidden_features=4, depth=1)
    inputs = [[0.1, 0.2], [0.2, -0.1]]
    model.fit(inputs, [0.1, 0.2])
    model.module.train()
    first_inside, release, first_done, second_started = (Event() for _ in range(4))
    modes = []

    def inspect(module, args):
        if not first_inside.is_set():
            first_inside.set()
            if not (release.wait(5)):
                pytest.fail("Unexpected result.")
        else:
            if not (first_done.wait(5)):
                pytest.fail("Unexpected result.")
        modes.append(module.training)

    def predict(started=None, done=None):
        if started is not None:
            started.set()
        try:
            return model.predict(inputs)
        finally:
            if done is not None:
                done.set()

    mark = model.module.register_forward_pre_hook(inspect)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(predict, done=first_done)
            if not (first_inside.wait(5)):
                pytest.fail("Unexpected result.")
            second = pool.submit(predict, started=second_started)
            if not (second_started.wait(5)):
                pytest.fail("Unexpected result.")
            release.set()
            if not arrays_equal(first.result(timeout=5), second.result(timeout=5)):
                pytest.fail("Numerical results differ.")
    finally:
        release.set()
        mark.remove()
    if modes != [False, False]:
        pytest.fail("Unexpected result.")
    if not (model.module.training):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_checkpoint_restores_predictions_optimizer_history_and_next_shuffle(
    framework, task, tmp_path
):
    _framework(framework)
    x = np.random.default_rng(23).normal(size=(8, 2)).astype("float32") * 0.2
    y = x[:, 0] * 0.2 + 0.1
    if task == "classification":
        y = np.arange(8) % 2
    backend = "torch" if framework == "torch" else "jax"
    model = oq.Model(task=task, framework=framework, hidden_features=4, depth=1, backend=backend)
    model.fit(x, y, epochs=2, batch_size=4, microbatch_size=2, shuffle=True)
    expected = model.predict(x)
    path = tmp_path / "saved.oqm"
    if model.save(path) != path:
        pytest.fail("Unexpected result.")
    if list(tmp_path.iterdir()) != [path]:
        pytest.fail("Unexpected result.")
    restored = oq.Model.load(path, device="cpu", backend=backend)
    if not (restored.trainer.updates == model.trainer.updates == 4):
        pytest.fail("Unexpected result.")
    if restored.history != model.history:
        pytest.fail("Unexpected result.")
    if restored.architecture.fingerprint != model.architecture.fingerprint:
        pytest.fail("Unexpected result.")
    if restored._rng.bit_generator.state != model._rng.bit_generator.state:
        pytest.fail("Unexpected result.")
    if not arrays_close(restored.predict(x), expected, atol=1e-6):
        pytest.fail("Numerical results differ.")
    for current in (model, restored):
        current.fit(x, y, batch_size=4, microbatch_size=2, shuffle=True)
    if not (restored.trainer.updates == model.trainer.updates == 6):
        pytest.fail("Unexpected result.")
    if framework == "torch":
        for name, value in model.module.values.items():
            if not arrays_equal(value.detach(), restored.module.values[name].detach()):
                pytest.fail("Numerical results differ.")
    else:
        for name, value in model.trainer.parameters.items():
            if not arrays_close(value, restored.trainer.parameters[name], atol=1e-7):
                pytest.fail("Numerical results differ.")
    if not arrays_close(restored.predict(x), model.predict(x), atol=1e-6):
        pytest.fail("Numerical results differ.")


def test_custom_architecture_and_atomic_save_failure(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    architecture = oq.HybridArchitecture(2, 1, hidden_features=4, depth=1, norm_epsilon=2e-5)
    model = oq.Model(architecture=architecture, backend="torch")
    x = [[0.1, 0.2], [0.2, -0.1]]
    model.fit(x, [0.1, 0.2])
    path = model.save(tmp_path / "nested" / "model.oqm")
    before = path.read_bytes()

    def broken(*_):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(model.trainer, "state_dict", broken)
    with pytest.raises(OSError, match="interrupted"):
        model.save(path)
    if path.read_bytes() != before:
        pytest.fail("Unexpected result.")
    loaded = oq.Model.load(path, backend="torch")
    if loaded.architecture.fingerprint != architecture.fingerprint:
        pytest.fail("Unexpected result.")
    if not arrays_equal(model.predict(x), loaded.predict(x)):
        pytest.fail("Numerical results differ.")


def test_interrupted_checkpoint_writer_keeps_old_bytes_and_removes_partial_file(tmp_path):
    from openqml.qml._archive import atomic_write

    path = tmp_path / "training.state"
    path.write_bytes(b"complete old checkpoint")

    def interrupted(stream):
        stream.write(b"partial replacement")
        raise OSError("interrupted during serialization")

    with pytest.raises(OSError, match="during serialization"):
        atomic_write(path, interrupted)
    if path.read_bytes() != b"complete old checkpoint":
        pytest.fail("Unexpected result.")
    if list(tmp_path.iterdir()) != [path]:
        pytest.fail("Unexpected result.")
    atomic_write(path, lambda stream: stream.write(b"complete replacement"))
    if path.read_bytes() != b"complete replacement":
        pytest.fail("Unexpected result.")


def test_checkpoint_rejects_unfitted_malformed_oversized_and_traversal_archives(tmp_path):
    with pytest.raises(oq.ValidationError, match="fit"):
        oq.Model().save(tmp_path / "none")
    for name, content in [("garbage", b"unrecognized"), ("empty", b"")]:
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(oq.ValidationError):
            oq.Model.load(path)
    path = tmp_path / "bad.oqm"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../escaped", "bad")
        archive.writestr("model.json", "{}")
    with pytest.raises(oq.ValidationError):
        oq.Model.load(path)
    if (tmp_path.parent / "escaped").exists():
        pytest.fail("Unexpected result.")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("model.json", json.dumps({"format": "unknown"}))
        archive.writestr("training", "x" * 10000)
    with pytest.raises(oq.ResourceError):
        oq.Model.load(path, max_bytes=100)
    with pytest.raises(oq.ValidationError, match="format"):
        oq.Model.load(path)


def test_torch_model_load_uses_tensor_records_without_torch_pickle_loader(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    model = oq.Model(hidden_features=4, depth=1, backend="torch")
    inputs = [[0.1, 0.2], [0.2, -0.1]]
    model.fit(inputs, [0.1, 0.2])
    path = model.save(tmp_path / "model.oqm")

    def forbidden(*args, **kwargs):
        pytest.fail("Model.load must not deserialize Torch pickle objects")

    monkeypatch.setattr(torch, "load", forbidden)
    read = zipfile.ZipExtFile.read

    def bounded_read(stream, size=-1):
        if stream.name in {"model.json", "training"}:
            if not (size > 0):
                pytest.fail("Unexpected result.")
        return read(stream, size)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", bounded_read)
    restored = oq.Model.load(path, backend="torch")
    if not arrays_equal(model.predict(inputs), restored.predict(inputs)):
        pytest.fail("Numerical results differ.")


def test_training_tree_cannot_reuse_tensor_records():
    pytest.importorskip("torch")
    from openqml.qml._checkpoint import _restore_tree

    tree = {"list": [{"tensor": 0}, {"tensor": 0}]}
    with pytest.raises(oq.ValidationError, match="unique"):
        _restore_tree(tree, {"array_0": np.zeros(1)}, set())


def test_deep_training_state_archive_codec():
    import pytest

    from openqml.errors import ResourceError, ValidationError
    from openqml.ir._serialization import bounded_json, load_json
    from openqml.qml._checkpoint import _restore_tree, _tensor_tree

    pytest.importorskip("torch")
    tree = 7
    for _ in range(1200):
        tree = [tree]
    encoded = _tensor_tree(tree, [])
    text = bounded_json(encoded, 100_000)
    restored = _restore_tree(load_json(text, 100_000), {}, set())
    for _ in range(1200):
        restored = restored[0]
    if restored != 7:
        pytest.fail("Deep training state did not roundtrip.")
    with pytest.raises(ResourceError, match="node budget"):
        _restore_tree(encoded, {}, set(), max_nodes=100)
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValidationError, match="cycle"):
        _tensor_tree(cyclic, [])
