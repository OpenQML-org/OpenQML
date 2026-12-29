"""One atomic model archive over the existing native training checkpoints."""

import io
import json
import math
import os
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir._serialization import bounded_json, load_json
from ..ir._traversal import run_frames
from ..ir.core import integer
from ._archive import check_npz_payload, read_zip_member
from ._model_tasks import model_task
from .architecture import HybridArchitecture

_CONFIG = (
    "input_features",
    "output_features",
    "task",
    "framework",
    "hidden_features",
    "depth",
    "num_qubits",
    "quantum_depth",
    "lr",
    "seed",
)


def _is_finite_real(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _tensor_tree(value, arrays):
    """Encode Torch training state without recursive Python frames or pickle."""
    import torch

    active = set()
    limit = resolve_memory_budget_bytes() // 128
    work = 0

    def walk(item):
        nonlocal work
        work += 1
        if work > limit:
            raise ResourceError("Training-state tree exceeds the available memory budget.")
        if isinstance(item, torch.Tensor):
            index = len(arrays)
            host = item.detach().cpu()
            if host.dtype == torch.bfloat16:
                arrays.append(host.contiguous().view(torch.int16).numpy())
                return {"bfloat16": index}
            arrays.append(host.numpy())
            return {"tensor": index}
        if item is None or type(item) in {bool, int, float, str}:
            return {"scalar": item}
        if not isinstance(item, (dict, tuple, list)):
            raise ValidationError(
                "Model training state contains an unsupported object; use native checkpoints."
            )
        key = id(item)
        if key in active:
            raise ValidationError("Training-state tree contains a cycle.")
        active.add(key)
        try:
            result = []
            if isinstance(item, dict):
                for k, v in item.items():
                    encoded_key = yield (k,)
                    encoded_value = yield (v,)
                    result.append([encoded_key, encoded_value])
                return {"dict": result}
            for v in item:
                result.append((yield (v,)))
            return {"tuple" if isinstance(item, tuple) else "list": result}
        finally:
            active.remove(key)

    return run_frames(walk, value)


def _restore_tree(tree, arrays, seen, *, max_nodes=None):
    import torch

    limit = resolve_memory_budget_bytes() // 128
    if max_nodes is not None:
        limit = min(limit, integer(max_nodes, "max_nodes"))
    work = 0
    active = set()

    def walk(node):
        nonlocal work
        work += 1
        if work > limit:
            raise ResourceError("Training-state tree exceeds its node budget.")
        if not isinstance(node, dict) or len(node) != 1:
            raise ValidationError("Malformed training-state tree.")
        if id(node) in active:
            raise ValidationError("Training-state tree contains a cycle.")
        kind, value = next(iter(node.items()))
        if kind in {"tensor", "bfloat16"}:
            index = integer(value, "tensor index")
            if index in seen:
                raise ValidationError("Training-state tensor indices must be unique.")
            seen.add(index)
            key = f"array_{index}"
            if key not in arrays:
                raise ValidationError("Missing training-state tensor.")
            array = arrays[key]
            if kind == "bfloat16":
                if array.dtype != np.dtype("int16"):
                    raise ValidationError("Malformed bfloat16 training tensor.")
                value = torch.from_numpy(array).view(torch.bfloat16)
            else:
                value = torch.from_numpy(array)
            if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(
                value
            ).all():
                raise ValidationError("Training tensors must be finite.")
            return value
        if kind == "scalar" and (value is None or type(value) in {bool, int, float, str}):
            return value
        active.add(id(node))
        try:
            if kind in {"tuple", "list"} and isinstance(value, list):
                result = []
                for v in value:
                    result.append((yield (v,)))
                return tuple(result) if kind == "tuple" else result
            if kind == "dict" and isinstance(value, list):
                restored = {}
                for entry in value:
                    if not isinstance(entry, list) or len(entry) != 2:
                        raise ValidationError("Malformed training-state dictionary entry.")
                    k = yield (entry[0],)
                    v = yield (entry[1],)
                    try:
                        if k in restored:
                            raise ValidationError("Duplicate training-state dictionary key.")
                        restored[k] = v
                    except (TypeError, RecursionError) as exc:
                        raise ValidationError("Invalid training-state dictionary key.") from exc
                return restored
            raise ValidationError("Unsupported training-state tree node.")
        finally:
            active.remove(id(node))

    return run_frames(walk, tree)


def save_model(model, path):
    if model.trainer is None:
        raise ValidationError("Call fit before save.")
    if model.framework == "torch" and (
        model.module.tensor_mesh is not None or model.trainer.distributed
    ):
        raise ValidationError("Use native checkpoints for distributed training meshes.")
    micro = (
        model.trainer.microbatch_size
        if model.framework == "torch"
        else model.trainer.options.get("microbatch_size", 32)
    )
    metadata = {
        "format": "openqml.model.v1",
        "config": {name: getattr(model, name) for name in _CONFIG},
        "architecture": model.architecture.to_dict(),
        "microbatch_size": micro,
        "history": model.history,
        "best_epoch": model.best_epoch,
        "stopped_epoch": model.stopped_epoch,
        "shuffle_rng": model._rng.bit_generator.state,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=path.name + ".") as folder:
        folder = Path(folder)
        if model.framework == "torch":
            arrays = []
            metadata["state_tree"] = _tensor_tree(model.trainer.state_dict(), arrays)
            with (folder / "training").open("wb") as stream:
                np.savez_compressed(stream, **{f"array_{i}": v for i, v in enumerate(arrays)})
        else:
            model.trainer.save(folder / "training")
        try:
            manifest = bounded_json(metadata, resolve_memory_budget_bytes())
        except (TypeError, ValueError) as exc:
            raise ValidationError("Model checkpoint metadata must be finite JSON.") from exc
        archive_path = folder / "archive"
        with archive_path.open("wb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("model.json", manifest)
                archive.write(folder / "training", "training")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(archive_path, path)
    return path


def load_model(cls, path, *, device, backend, max_bytes):
    maximum = integer(max_bytes, "max_bytes", 1)
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.infolist()
            if len(info) != 2 or {v.filename for v in info} != {"model.json", "training"}:
                raise ValidationError("Model checkpoint must contain metadata and training state.")
            if sum(v.file_size for v in info) > maximum:
                raise ResourceError("Model checkpoint exceeds max_bytes.")
            manifest = read_zip_member(archive, archive.getinfo("model.json"), maximum)
            metadata = load_json(manifest.decode("utf-8"), maximum, label="Model checkpoint")
            if not isinstance(metadata, dict) or metadata.get("format") != "openqml.model.v1":
                raise ValidationError("Unsupported model checkpoint format.")
            training = read_zip_member(
                archive, archive.getinfo("training"), maximum - len(manifest)
            )
            check_npz_payload(training, maximum)
            config = metadata["config"]
            if not isinstance(config, dict) or set(config) != set(_CONFIG):
                raise ValidationError("Malformed model checkpoint configuration.")
            specification = metadata["architecture"]
            if not isinstance(specification, dict):
                raise ValidationError("Malformed model checkpoint architecture.")
            if integer(specification["depth"], "depth", 1) > maximum // 64:
                raise ResourceError("Model architecture exceeds the checkpoint size budget.")
            architecture = HybridArchitecture.from_dict(specification)
            if 4 * sum(np.prod(p.shape, dtype=object) for p in architecture.parameters) > maximum:
                raise ResourceError("Model parameters exceed the checkpoint size budget.")
            task = model_task(config["task"])
            task_plan = None if task is None else task.build(config)
            if task_plan is not None:
                task_plan.validate_architecture(architecture)
            micro = integer(metadata["microbatch_size"], "microbatch_size", 1)
            rng = np.random.default_rng()
            rng.bit_generator.state = metadata["shuffle_rng"]
            history = metadata["history"]
            if not isinstance(history, list) or any(
                not isinstance(row, dict)
                or set(row) not in ({"loss", "updates"}, {"loss", "updates", "val_loss"})
                or (row["loss"] is None and row["updates"] != 0)
                or (row["loss"] is not None and not _is_finite_real(row["loss"]))
                or ("val_loss" in row and not _is_finite_real(row["val_loss"]))
                or integer(row["updates"], "updates") < 0
                for row in history
            ):
                raise ValidationError("Malformed model training history.")
            arguments = dict(config, device=device, backend=backend)
            if task_plan is None:
                arguments["architecture"] = architecture
            model = cls(**arguments)
            if task_plan is not None:
                model._task_plan, model.architecture = task_plan, architecture
            state, dtypes = None, None
            if model.framework == "torch":
                import torch

                with np.load(io.BytesIO(training), allow_pickle=False) as arrays:
                    seen = set()
                    state = _restore_tree(
                        metadata["state_tree"], arrays, seen, max_nodes=len(manifest)
                    )
                    if set(arrays.files) != {f"array_{index}" for index in seen}:
                        raise ValidationError("Model archive contains unused training tensors.")
                values = state["model"]
                allowed = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
                dtypes = {}
                for parameter in architecture.parameters:
                    value = values[f"values.{parameter.name}"]
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.dtype not in allowed
                        or value.shape != parameter.shape
                    ):
                        raise ValidationError("Saved model parameter shape or dtype is invalid.")
                    dtypes[parameter.name] = value.dtype
            model._build(
                config["input_features"], config["output_features"], micro, parameter_dtypes=dtypes
            )
            if model.architecture.fingerprint != architecture.fingerprint:
                raise ValidationError("Model configuration and saved architecture differ.")
            if state is not None:
                model.trainer.load_state_dict(state)
            else:
                with tempfile.TemporaryDirectory(prefix="openqml-load-") as folder:
                    payload = Path(folder) / "training"
                    payload.write_bytes(training)
                    model.trainer.load(payload, max_bytes=maximum)
            model._rng, model.history = rng, history
            for name in ("best_epoch", "stopped_epoch"):
                value = metadata.get(name)
                if value is not None and integer(value, name, 1) > len(history):
                    raise ValidationError("Model selection epoch exceeds the training history.")
                setattr(model, name, value)
            return model
    except (
        zipfile.BadZipFile,
        zlib.error,
        json.JSONDecodeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        TypeError,
        ValueError,
        OverflowError,
        EOFError,
        RecursionError,
    ) as exc:
        if isinstance(exc, (ValidationError, ResourceError)):
            raise
        raise ValidationError("Malformed model checkpoint.") from exc
