"""Budgeted computational-basis measurements for qubit tensor trains."""

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import BackendError, NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from . import _rust


def _numpy_samples(sites, draws):
    size = len(draws)
    bits = np.empty(draws.shape, dtype=np.uint8)
    rows = np.arange(size)
    prefix = np.ones((size, 1), dtype=np.complex128)
    for i, site in enumerate(sites):
        candidates = (prefix @ site.reshape(site.shape[0], -1)).reshape(size, 2, site.shape[2])
        probs = np.sum(np.abs(candidates) ** 2, axis=2)
        total = probs[:, 0] + probs[:, 1]
        if not np.all(np.isfinite(total) & (total > 0)):
            raise NumericalError("Invalid conditional MPS measurement probability.")
        b = (draws[:, i] >= probs[:, 0] / total).astype(np.intp)
        bits[:, i] = b
        prefix = candidates[rows, b] / np.sqrt(probs[rows, b, None])
    return bits


class _CanonicalMPSSampler:
    """Reuse a canonical register across bounded batches of independent draws.

    A nontrivial final bond represents the unmeasured canonical suffix of a
    longer register. The caller accounts for the resident source tensors.
    """

    def __init__(self, sites, workspace, *, backend="auto", workers=0):
        if backend not in ("auto", "numpy", "rust"):
            raise ValidationError("MPS sampling backend must be 'auto', 'numpy', or 'rust'.")
        self.workers = integer(workers, "workers")
        if self.workers > np.iinfo(np.uintp).max:
            raise ValidationError("workers exceeds the native size limit.")
        self.width = width = len(sites)
        if not width:
            raise ValidationError("MPS measurement needs a nonempty register.")
        previous = rank = 1
        count = 0
        for site in sites:
            if (
                not isinstance(site, np.ndarray)
                or site.ndim != 3
                or site.shape[:2] != (previous, 2)
                or site.shape[2] < 1
                or site.dtype.kind not in "cfiub"
            ):
                raise ValidationError("MPS measurement needs compatible binary site tensors.")
            previous = site.shape[2]
            rank = max(rank, previous)
            count += site.size

        # Includes uniforms, bits, per-worker prefix groups, and contraction scratch.
        self._per_shot = 10 * width + 192 * rank + 192
        self._sites = sites
        self._packed = None
        fixed = 64 * width
        native_bytes = fixed + 16 * count + 48 * width
        native = backend != "numpy" and _rust.mps_sampling_kernel() is not None
        if backend == "rust" and not native:
            raise BackendError("The Rust MPS measurement engine is unavailable.")
        if native and native_bytes + self._per_shot <= workspace:
            bonds = np.fromiter((1, *(site.shape[2] for site in sites)), np.uintp, count=width + 1)
            data = np.empty(count, dtype=np.complex128)
            start = 0
            for site in sites:
                end = start + site.size
                data[start:end].reshape(site.shape)[...] = site
                start = end
            self._packed = (bonds, data)
            fixed = native_bytes
        elif backend == "rust":
            raise ResourceError("Packed Rust MPS measurements exceed the available memory.")
        self._capacity = (workspace - fixed) // self._per_shot
        if self._capacity < 1:
            raise ResourceError("MPS measurement workspace exceeds the available memory.")
        self.backend = "rust" if self._packed is not None else "numpy"
        self.last_workers = 1

    def batches(self, shots, rng):
        for start in range(0, shots, self._capacity):
            draws = rng.random((min(self._capacity, shots - start), self.width))
            if self._packed is None:
                yield _numpy_samples(self._sites, draws)
            else:
                bits, self.last_workers = _rust.sample_mps(*self._packed, draws, self.workers)
                yield bits


def _sample_tensor_train(state, *, shots, seed, backend, workers, max_memory_mb):
    from .tensor_train import TensorTrainState

    shots = integer(shots, "shots", 1)
    if any(d != 2 for d in state.phys_dims):
        raise ValidationError("MPS bit measurements require qubit physical dimensions.")
    budget = resolve_memory_budget_bytes(max_memory_mb)
    output_bytes = shots * state.n_sites
    complex_size = 16 * sum(core.size for core in state.cores)
    biggest = 16 * max(core.size for core in state.cores)
    if output_bytes + 3 * complex_size + 16 * biggest + 768 * state.n_sites > budget:
        raise ResourceError("MPS sampling and right-canonicalization exceed max_memory_mb.")
    # Canonicalization may use overwrite-enabled LAPACK on contiguous views.
    copies = [np.array(core, dtype=np.complex128, copy=True) for core in state.cores]
    canonical = TensorTrainState(copies).canonicalize().cores
    del copies
    resident = complex_size + sum(core.nbytes for core in canonical) + 512 * state.n_sites
    sampler = _CanonicalMPSSampler(
        canonical, budget - resident - output_bytes, backend=backend, workers=workers
    )
    rng = np.random.default_rng(seed)
    samples = np.empty((shots, state.n_sites), dtype=np.uint8)
    start = 0
    for block in sampler.batches(shots, rng):
        samples[start : start + len(block)] = block
        start += len(block)
    return samples
