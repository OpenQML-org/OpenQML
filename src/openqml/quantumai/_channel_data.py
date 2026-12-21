"""Column-selectable supervised records. No built-in corpus or label dictionary."""

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..errors import ValidationError
from ._state_workspace import require_bytes


def records(source, features, target, budget):
    """Read a text column or a sequence of numeric columns without evaluating Python objects."""
    numeric = not isinstance(features, str)
    columns = tuple(features) if numeric else (features,)
    names = (*columns, target)
    if (
        not columns
        or not all(isinstance(x, str) and x for x in names)
        or len(set(names)) != len(names)
    ):
        raise ValidationError("Choose distinct, nonempty input and target field names.")

    def unpack(row, line):
        if not isinstance(row, Mapping):
            raise ValidationError(f"Record {line} must be a mapping.")
        try:
            value = [float(row[k]) for k in columns] if numeric else row[features]
            label = row[target]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"Invalid input or target field in record {line}: {exc}") from exc
        if value is None or label is None:
            raise ValidationError(f"Missing input or target in record {line}.")
        return value, label

    if isinstance(source, (str, Path)):
        path = Path(source)
        ext = path.suffix.lower()
        if ext == ".npz":
            try:
                with ZipFile(path) as archive:
                    keys = {name + ".npy" for name in names}
                    members = [item for item in archive.infolist() if item.filename in keys]
                    if len(members) != len(keys) or {i.filename for i in members} != keys:
                        raise ValidationError("Each selected NPZ field must appear exactly once.")
                    require_bytes(
                        sum(i.file_size for i in members), budget, "Selected training arrays"
                    )
            except BadZipFile as exc:
                raise ValidationError("Invalid training archive.") from exc
            with np.load(path, allow_pickle=False) as data:
                if not set(names).issubset(data.files):
                    raise ValidationError("Training archive is missing a selected field.")
                arrays = {key: data[key] for key in names}
                if (
                    any(not a.ndim for a in arrays.values())
                    or len({len(a) for a in arrays.values()}) != 1
                ):
                    raise ValidationError(
                        "Each selected array must have the same number of examples."
                    )
                for i in range(len(arrays[target])):
                    yield unpack({k: a[i] for k, a in arrays.items()}, i + 1)
            return
        if ext not in (".csv", ".jsonl", ".ndjson"):
            raise ValidationError("Use CSV, JSONL, NDJSON or a pickle-free NPZ archive.")
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            if ext == ".csv":
                reader = csv.DictReader(stream, strict=True)
                try:
                    header = reader.fieldnames or []
                    if len(header) != len(set(header)) or not set(names).issubset(header):
                        raise ValidationError(
                            "CSV headers must be unique and include all selected fields."
                        )
                    for row in reader:
                        yield unpack(row, reader.line_num)
                except csv.Error as exc:
                    raise ValidationError(f"Invalid CSV at line {reader.line_num}.") from exc
            else:
                for i, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError as exc:
                        raise ValidationError(f"Invalid JSON at line {i}.") from exc
                    yield unpack(row, i)
    else:
        for i, row in enumerate(source, 1):
            yield unpack(row, i)
