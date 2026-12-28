"""Tensor archive validation and shared atomic checkpoint writes."""

import io
import os
import stat
import tempfile
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..errors import ResourceError, ValidationError


def atomic_write(path, writer):
    """Replace a checkpoint only after its complete writer succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(handle, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def check_npz_payload(payload, maximum, *, selected=None, trusted_legacy=False):
    from ..ir.core import integer

    maximum = integer(maximum, "max_bytes", 1)
    if not isinstance(trusted_legacy, bool):
        raise ValidationError("trusted_legacy must be a boolean.")
    try:
        return _check_npz_payload(
            payload, maximum, selected=selected, trusted_legacy=trusted_legacy
        )
    except (ValidationError, ResourceError):
        raise
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        ValueError,
        RuntimeError,
        OverflowError,
        OSError,
    ) as exc:
        raise ValidationError("Malformed training tensor archive.") from exc


def check_zip_member(item):
    name = item.filename
    if (
        not name
        or item.is_dir()
        or "\x00" in name
        or ".." in name
        or any(c in name for c in "/\\:")
    ):
        raise ValidationError("Checkpoint archive member path is not allowed.")
    if item.flag_bits & 0x1:
        raise ValidationError("Encrypted checkpoint archive members are not supported.")
    mode = item.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if file_type and file_type != stat.S_IFREG:
        raise ValidationError("Checkpoint archive members must be regular files.")
    if item.file_size < 0 or item.compress_size < 0:
        raise ValidationError("Checkpoint archive member sizes must be nonnegative.")
    if item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValidationError("Unsupported checkpoint compression method.")
    if item.compress_type == zipfile.ZIP_STORED and item.compress_size != item.file_size:
        raise ValidationError("Inconsistent stored checkpoint member size.")


def read_zip_member(archive, item, remaining):
    check_zip_member(item)
    if remaining < 0 or item.file_size > remaining:
        raise ResourceError("Model checkpoint exceeds max_bytes.")
    try:
        with archive.open(item) as stream:
            # A sized read limits DEFLATE output before the stream checks its CRC.
            value = stream.read(item.file_size + 1)
    except (RuntimeError, zlib.error, OverflowError, zipfile.BadZipFile, EOFError) as exc:
        raise ValidationError("Cannot decompress the checkpoint member.") from exc
    if len(value) > remaining:
        raise ResourceError("Model checkpoint exceeds max_bytes.")
    if len(value) != item.file_size:
        raise ValidationError("Checkpoint member size differs from its declaration.")
    return value


@contextmanager
def checked_npz(path, maximum, *, selected=None, trusted_legacy=False):
    """Preflight and read the same open archive, with a caller-owned byte budget."""
    with Path(path).open("rb") as stream:
        size = check_npz_payload(stream, maximum, selected=selected, trusted_legacy=trusted_legacy)
        stream.seek(0)
        with np.load(stream, allow_pickle=trusted_legacy, max_header_size=maximum) as archive:
            yield archive, size


def _check_npz_payload(payload, maximum, *, selected=None, trusted_legacy=False):
    source = io.BytesIO(payload) if isinstance(payload, (bytes, bytearray)) else payload
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if len(members) > max(1, maximum // 256):
            raise ResourceError("Training tensor archive exceeds member count budget.")
        if len({item.filename for item in members}) != len(members):
            raise ValidationError("Training tensor archive contains duplicate members.")
        if selected is not None:
            selected = {key + ".npy" for key in selected}
            members = [item for item in members if item.filename in selected]
            if {item.filename for item in members} != selected:
                raise ValidationError("Training archive is missing a selected field.")
        total = sum(item.file_size for item in members)
        if total > maximum:
            raise ResourceError("Expanded training tensors exceed max_bytes.")
        max_dim = int(np.iinfo(np.intp).max)
        for item in members:
            check_zip_member(item)
            if not item.filename.endswith(".npy") or len(item.filename) <= 4:
                raise ValidationError("Training tensor members must be top-level NPY files.")
            with archive.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                if version not in {(1, 0), (2, 0), (3, 0)}:
                    raise ValidationError("Unsupported training tensor format version.")
                length_size = 2 if version == (1, 0) else 4
                encoded = stream.read(length_size)
                if len(encoded) != length_size:
                    raise ValidationError("Truncated training tensor header.")
                length = int.from_bytes(encoded, "little")
                if length > min(maximum, item.file_size - 8 - length_size):
                    raise ResourceError("Training tensor header exceeds its size budget.")
                header = stream.read(length)
                if len(header) != length:
                    raise ValidationError("Truncated training tensor header.")
                # All supported NPY header encodings use the same parser; v3
                # admits Unicode dtype field names.
                header_stream = io.BytesIO(encoded + header)
                if version == (1, 0):
                    reader = np.lib.format.read_array_header_1_0
                elif version == (2, 0):
                    reader = np.lib.format.read_array_header_2_0
                else:
                    reader = getattr(np.lib.format, "_read_array_header", None)
                    if reader is None:
                        from numpy.lib import _format_impl

                        reader = _format_impl._read_array_header
                    shape, _, dtype = reader(header_stream, version, max_header_size=maximum)
                if version != (3, 0):
                    shape, _, dtype = reader(header_stream, max_header_size=maximum)
                if dtype.hasobject and not trusted_legacy:
                    raise ValidationError("Training tensors must be pickle-free numeric arrays.")
                # NumPy versions have different dimensionality limits. Probe
                # the installed runtime using a one-element array, not the
                # declared (potentially enormous) shape.
                np.empty((1,) * len(shape), dtype=np.uint8)
                elements = 1
                for dim in shape:
                    if dim < 0:
                        raise ValidationError("Training tensor dimensions must be nonnegative.")
                    if dim > max_dim:
                        raise ResourceError("Declared tensor shape exceeds max_bytes.")
                    elements *= dim
                    if elements > maximum:
                        raise ResourceError("Declared tensor shape exceeds max_bytes.")
                required = elements * dtype.itemsize
                if required > maximum:
                    raise ResourceError("Declared tensor shape exceeds max_bytes.")
                if not dtype.hasobject and required != item.file_size - (8 + length_size + length):
                    raise ValidationError("Tensor shape and stored payload size differ.")
        return total
