"""Atomic, pickle-free JAX architecture/optimizer checkpoints."""

import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ...errors import ResourceError, ValidationError
from ...ir._serialization import load_json
from ...ir.core import integer
from .._archive import atomic_write, check_npz_payload
from ..training import DepthSchedule


def _layout(tree):
    import jax

    pairs, definition = jax.tree_util.tree_flatten_with_path(tree)
    records = [
        {
            "path": jax.tree_util.keystr(path),
            "shape": list(np.shape(value)),
            "dtype": str(value.dtype) if hasattr(value, "dtype") else str(np.asarray(value).dtype),
        }
        for path, value in pairs
    ]
    return records, definition, [value for _, value in pairs]


def _tree_schema(definition):
    node = definition.node_data()
    if node is None:
        return None
    kind, metadata = node
    name = f"{kind.__module__}.{kind.__qualname__}"
    try:
        metadata = json.dumps(metadata, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        # Custom PyTrees may carry non-JSON auxiliary objects.
        metadata = repr(metadata)
    return [name, metadata, [_tree_schema(child) for child in definition.children()]]


def save_network(trainer, path):
    layout, definition, leaves = _layout((trainer.parameters, trainer.optimizer_state))
    metadata = {
        "format": "openqml.network.training.v2",
        "architecture": trainer.model.architecture.fingerprint,
        "architecture_spec": trainer.model.architecture.to_dict(),
        "active_depth": trainer.model.active_depth,
        "depth_schedule": trainer.depth_schedule.stages,
        "updates": trainer.updates,
        "attempts": trainer.attempts,
        "layout": layout,
        "tree": _tree_schema(definition),
    }
    try:
        encoded_metadata = json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Network checkpoint metadata must be finite JSON.") from exc

    def write(stream):
        arrays = {}
        for i, value in enumerate(leaves):
            array = np.asarray(value)
            arrays[f"leaf_{i}"] = array.view(np.uint16) if str(array.dtype) == "bfloat16" else array
        np.savez_compressed(
            stream,
            metadata=np.asarray(encoded_metadata),
            **arrays,
        )

    return atomic_write(path, write)


def load_network(trainer, path, *, max_bytes=256 * 2**20):
    maximum = integer(max_bytes, "max_bytes", 1)
    with Path(path).open("rb") as stream:
        check_npz_payload(stream, maximum)
        import jax

        expected, definition, templates = _layout((trainer.parameters, trainer.optimizer_state))
        stream.seek(0)
        try:
            with np.load(stream, allow_pickle=False, max_header_size=maximum) as data:
                if "metadata" not in data.files:
                    raise ValidationError("Network checkpoint is missing metadata.")
                raw_meta = data["metadata"]
                if raw_meta.ndim != 0 or raw_meta.dtype.kind not in {"U", "S"}:
                    raise ValidationError("Network checkpoint metadata must be a JSON string.")
                meta_text = raw_meta.item()
                if isinstance(meta_text, bytes):
                    meta_text = meta_text.decode("utf-8")
                metadata = load_json(meta_text, maximum, label="Network checkpoint")
                if not isinstance(metadata, dict):
                    raise ValidationError("Network checkpoint metadata must be a JSON object.")
                version = metadata.get("format")
                if version == "openqml.network.training.v1":
                    tree = str(definition)
                elif version == "openqml.network.training.v2":
                    tree = _tree_schema(definition)
                else:
                    raise ValidationError("Unsupported network checkpoint format.")
                if (
                    metadata.get("architecture") != trainer.model.architecture.fingerprint
                    or metadata.get("layout") != expected
                    or metadata.get("tree") != tree
                    or set(data.files)
                    != {"metadata", *(f"leaf_{i}" for i in range(len(templates)))}
                ):
                    raise ValidationError(
                        "Network checkpoint architecture/optimizer layout differs."
                    )
                schedule = DepthSchedule(metadata["depth_schedule"])
                trainer.model.architecture.active(schedule.stages[-1][1])
                depth = trainer.model.architecture.active(metadata["active_depth"])
                updates = integer(metadata["updates"], "updates", 0)
                attempts = integer(metadata["attempts"], "attempts", updates)
                if depth not in (
                    schedule.depth_at(updates),
                    schedule.depth_at(max(0, updates - 1)),
                ):
                    raise ValidationError("Checkpoint depth disagrees with its training schedule.")
                leaves = []
                for i, (record, template) in enumerate(zip(expected, templates, strict=True)):
                    value = data[f"leaf_{i}"]
                    if record["dtype"] == "bfloat16" and value.dtype in (
                        np.dtype("V2"),
                        np.dtype("uint16"),
                    ):
                        value = value.view(np.dtype(jax.numpy.bfloat16))
                    if list(value.shape) != record["shape"] or str(value.dtype) != record["dtype"]:
                        raise ValidationError("Network checkpoint tensor shape/dtype differs.")
                    if not np.isfinite(value).all():
                        raise ValidationError("Network checkpoint tensors must be finite.")
                    leaves.append(jax.device_put(value, getattr(template, "sharding", None)))
        except (
            BadZipFile,
            EOFError,
            KeyError,
            IndexError,
            AttributeError,
            RuntimeError,
            OverflowError,
            RecursionError,
            TypeError,
            ValueError,
            zlib.error,
        ) as exc:
            if isinstance(exc, (ValidationError, ResourceError)):
                raise
            raise ValidationError("Malformed network checkpoint state.") from exc
    parameters, optimizer_state = jax.tree_util.tree_unflatten(definition, leaves)
    model = trainer.model.with_depth(depth)
    trainer.parameters, trainer.optimizer_state = parameters, optimizer_state
    trainer.depth_schedule, trainer.model = schedule, model
    trainer.updates, trainer.attempts = updates, attempts
    trainer._compiled, trainer._compiled_model = None, None
    return trainer
