"""Device admission and loss contraction shared by channel learners."""

from __future__ import annotations

import math
from importlib import import_module

import numpy as np

from ..errors import BackendError, ValidationError
from ._state_transfer import sequence_loss
from ._state_workspace import require_bytes


def resolve_device(backend):
    """Select an admitted NVIDIA Triton device without changing the current GPU."""
    if not isinstance(backend, str):
        raise ValidationError("Choose 'auto', 'cpu' or 'cuda[:index]'.")
    if backend == "cpu":
        return None
    kind, sep, ordinal = backend.partition(":")
    if kind not in ("cuda", "auto") or (
        sep and (kind != "cuda" or not ordinal.isascii() or not ordinal.isdigit())
    ):
        raise ValidationError("Choose 'auto', 'cpu' or 'cuda[:index]'.")
    automatic = kind == "auto"
    try:
        import torch

        if torch.cuda.is_available() and torch.version.cuda is not None:
            count = torch.cuda.device_count()
            if count <= 0:
                if automatic:
                    return None
                raise BackendError("No NVIDIA CUDA device is visible.")
            if sep:
                # Bound the conversion by the enumerated devices, not Python's
                # arbitrary integer-literal limit or a fixed hardware count.
                ordinal = ordinal.lstrip("0") or "0"
                if len(ordinal) > len(str(count - 1)):
                    raise BackendError("Requested CUDA device is not visible.")
                index = int(ordinal)
            else:
                index = torch.cuda.current_device()
            if not 0 <= index < count:
                raise BackendError(f"CUDA device {index} is not visible.")
            choices = (
                (index,)
                if not automatic
                else (
                    index,
                    *(i for i in range(count) if i != index),
                )
            )
            for selected in choices:
                device = torch.device("cuda", selected)
                if torch.cuda.get_device_capability(device)[0] >= 8:
                    import_module("._transfer_triton", __package__)
                    return device
    except ImportError as exc:
        if not automatic:
            raise BackendError("Install openqml[gpu] for CUDA channel training.") from exc
    if not automatic:
        raise BackendError(
            "CUDA channel training requires a selected NVIDIA device with "
            "compute capability 8.0 or later and Triton."
        )
    return None


def gpu_batch(paths, device, budget, d, count):
    import torch

    from ..runtime.environment import _torch_free_device_memory
    from ._transfer_triton import TransferBatch

    device = torch.device(device)
    # CPU tensors (including Triton's interpreter) share the admitted host
    # workspace. Only an accelerator needs a separate device-memory limit.
    available = budget if device.type == "cpu" else _torch_free_device_memory(torch, device)
    if available is None:
        raise BackendError(f"{device} does not expose available memory.")
    require_bytes(
        64 * count * d * d + sum(map(len, paths)) * (128 * d + 64),
        min(available, budget),
        "Transfer workspace",
    )
    return TransferBatch(paths, device)


class PathObjective:
    """Likelihood over paths of already unscaled Kraus operators."""

    def __init__(self, paths, device, budget, d, count):
        self.paths = paths
        self.batch = None
        if device is not None:
            self.batch = gpu_batch(paths, device, budget, d, count)
        else:
            self.zeros = np.zeros(max(map(len, paths)), dtype=np.int64)

    def evaluate(self, matrices, grad):
        if self.batch is not None:
            return self.batch.evaluate(matrices, grad)
        # The C and NumPy transfer routines expect a normalized weight tensor.
        factor = math.sqrt(len(matrices) * matrices.shape[-1])
        w = np.ascontiguousarray(matrices[:, None]) / factor
        dw = None if grad is None else np.zeros_like(w)
        loss = math.fsum(
            sequence_loss(w, path, self.zeros[: len(path)], dw, channel=True) for path in self.paths
        )
        if grad is not None:
            grad += dw[:, 0] / factor
        return loss
