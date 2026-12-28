"""Initial Pauli moments of an MPS, shared by sparse Lindblad execution paths."""

import math

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError
from ._mps import mps_inner_product
from ._mps_readout import read_words
from .pauli_lindblad import _sites


class InitialMPS:
    def __init__(self, state, width, available, rows):
        from .tensor_train import TensorTrainState

        if (
            not isinstance(state, TensorTrainState)
            or state.n_sites != width
            or any(d != 2 for d in state.phys_dims)
        ):
            raise ValidationError(
                "The initial MPS must be a qubit TensorTrainState of the observable width."
            )
        self.sites = state.cores
        self.width = width
        self.rank = state.max_bond_dim
        self.resident = sum(core.nbytes + 256 for core in self.sites)
        transfer = 256 * self.rank**2 + 64 * width
        spare = available - self.resident - transfer
        if spare <= 0:
            raise ResourceError("Initial MPS and Lindblad orbit exceed max_memory_mb.")
        self.workspace = transfer + min(
            spare // 3, max(1, rows) * (1024 + 160 * width + 16 * self.rank**2)
        )
        self.available = available - self.resident - self.workspace
        self.norm = None

    def read(self, labels, work=None):
        # Charge the sparse word descriptions before expanding native bit masks.
        needed = sum(128 + 128 * (x | z).bit_count() for x, z in labels)
        if needed + 128 * self.rank**2 > self.workspace:
            raise ResourceError("Initial MPS Pauli readout exceeds max_memory_mb.")
        used = 0
        if self.norm is None:
            used = self.width
            if work is not None and used > work:
                raise ResourceError("Initial MPS Pauli readout exceeds max_work budget.")
            norm = mps_inner_product(self.sites, self.sites).real
            if not math.isfinite(norm) or norm <= 0:
                raise ValidationError("The initial MPS must have a positive finite norm.")
            self.norm = norm
        words = [tuple(_sites(*label)) for label in labels]
        values, transfers = read_words(
            self.sites,
            range(self.width),
            dict.fromkeys(word for word in words if word),
            self.workspace - needed,
            max_work=None if work is None else work - used,
        )
        moments = np.fromiter(
            (values[word] / self.norm if word else 1.0 for word in words),
            dtype=np.float64,
            count=len(words),
        )
        if not np.isfinite(moments).all() or np.any(np.abs(moments) > 1 + 1e-8):
            raise NumericalError("Initial MPS Pauli moments exceed their physical bounds.")
        return np.clip(moments, -1, 1, out=moments), used + transfers
