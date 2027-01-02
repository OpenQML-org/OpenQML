"""Momentum-resolved local quantum Fisher information (arXiv:2612.40099)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import NumericalError, ValidationError
from ..ir.core import integer
from ..sim.tensor_train import TensorTrainOperator, TensorTrainState
from ._state_workspace import budget_bytes, require_bytes, state_bytes


def _modes(n: int, modes: Sequence[int] | None) -> tuple[int, ...]:
    indices = tuple(range(n)) if modes is None else tuple(integer(m, "mode") for m in modes)
    if not indices or any(m >= n for m in indices) or len(set(indices)) != len(indices):
        raise ValidationError("Provide distinct Fourier mode indices from 0 to n_sites - 1.")
    return indices


@dataclass(frozen=True, slots=True)
class KProducibleFidelityBound:
    """Upper bound on squared Uhlmann fidelity with any k-producible state."""

    k: int
    modes: tuple[int, ...]
    mean_normalized_qfi: float
    infidelity_lower: float

    @property
    def fidelity_upper(self) -> float:
        return 1.0 - self.infidelity_lower


@dataclass(frozen=True, slots=True)
class MomentumQFIResult:
    """Local-generator QFI density at q = 2*pi*m/n_sites.

    The normalized density divides by the square of the maximum local
    generator spectral width. An identically scalar generator has zero QFI.
    Results refer to the supplied state, not an untruncated target state.
    """

    n_sites: int
    modes: tuple[int, ...]
    spectral_width: float
    normalized_qfi_density: np.ndarray
    source: str

    @property
    def qfi_density(self) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            values = (self.normalized_qfi_density * self.spectral_width) * self.spectral_width
        if not np.all(np.isfinite(values)):
            raise NumericalError("QFI density overflows; use normalized_qfi_density.")
        return values

    def k_producible_bound(self, k: int) -> KProducibleFidelityBound:
        """Select the subset with the strongest momentum-average fidelity bound.

        A k-producible mixed state is a convex mixture of tensor products
        over blocks of at most k sites. This is not a bound for general MPS
        bond dimension. Statistical and tensor truncation uncertainties are
        not included; use exact local SLD information for mixed states.
        """
        k = integer(k, "k", 1)
        if k >= self.n_sites or self.spectral_width == 0:
            return KProducibleFidelityBound(k, (), 0.0, 0.0)
        # Among subsets of any fixed cardinality, the largest values maximize
        # the bound, provided their mean is above the k-producible threshold.
        order = np.argsort(-self.normalized_qfi_density, kind="stable")
        counts = np.arange(1, len(order) + 1)
        means = np.cumsum(self.normalized_qfi_density[order]) / counts
        roundoff = 128 * np.finfo(np.float64).eps * self.n_sites * np.maximum(1.0, means)
        gaps = np.maximum(np.sqrt(np.maximum(means - roundoff, 0.0)) - math.sqrt(k), 0.0)
        bounds = (counts / (4.0 * self.n_sites)) * gaps**2
        best = int(np.argmax(bounds))
        if bounds[best] <= 0.0:
            return KProducibleFidelityBound(k, (), 0.0, 0.0)
        return KProducibleFidelityBound(
            k,
            tuple(self.modes[int(i)] for i in order[: best + 1]),
            float(means[best]),
            float(bounds[best]),
        )


def _result(n, indices, width, values, source):
    values = np.asarray(values, dtype=np.float64)
    # Per-mode QFI is bounded by n times the squared local spectral width;
    # tolerate ordinary contraction/eigensolver roundoff only.
    tol = 128 * np.finfo(np.float64).eps * n * max(1, n)
    if not np.all(np.isfinite(values)) or np.any(values < -tol) or np.any(values > n + tol):
        raise NumericalError("Momentum QFI violates the local-generator range.")
    values = np.clip(values, 0.0, n)
    values.flags.writeable = False
    return MomentumQFIResult(n, indices, width, values, source)


def _normalized_generators(generators, dims):
    """Center and normalize generators without squaring their physical scale."""
    matrices = []
    widths = []
    for generator, dimension in zip(generators, dims, strict=True):
        raw = np.asarray(generator)
        if raw.shape != (dimension, dimension):
            raise ValidationError("Each generator must match its site dimension.")
        a = np.asarray(raw, dtype=np.complex128)
        if not np.all(np.isfinite(a)):
            raise ValidationError("Each generator must be a finite local square matrix.")
        scale = float(np.max(np.maximum(np.abs(a.real), np.abs(a.imag))))
        a = a / (scale or 1.0)
        if not np.allclose(a, a.conj().T, rtol=1e-12, atol=1e-12):
            raise ValidationError("Local generators must be Hermitian.")
        a = 0.5 * (a + a.conj().T)
        eig = np.linalg.eigvalsh(a)
        span = float(eig[-1] - eig[0])
        width = span * scale
        if not math.isfinite(width):
            raise ValidationError("Local generator spectral width is not representable.")
        if span:
            a.flat[:: dimension + 1] -= 0.5 * (eig[0] + eig[-1])
            a /= span
        else:
            a.fill(0.0)
        matrices.append(a)
        widths.append(width)
    width = max(widths)
    if width:
        for matrix, w in zip(matrices, widths, strict=True):
            matrix *= w / width
    return matrices, width


def _fourier_mpo(matrices, mode):
    n = len(matrices)
    cores = []
    for j, matrix in enumerate(matrices):
        d = matrix.shape[0]
        # Integer modular phase avoids loss from large j*mode products.
        phase = np.exp(-2j * np.pi * ((j * mode) % n) / n)
        left, right = (1 if j == 0 else 2), (1 if j == n - 1 else 2)
        core = np.zeros((left, d, d, right), dtype=np.complex128)
        core[0, :, :, right - 1] = phase * matrix
        if j != n - 1:
            core[0, :, :, 0] = np.eye(d)
        if j:
            core[1, :, :, right - 1] = np.eye(d)
        cores.append(core)
    return TensorTrainOperator(cores)


def momentum_qfi_spectrum(
    state: TensorTrainState,
    generators: np.ndarray | Sequence[np.ndarray],
    *,
    modes: Sequence[int] | None = None,
    max_memory_mb: float | None = None,
    factorization_device: str = "cpu",
) -> MomentumQFIResult:
    """Evaluate pure-state local QFI with a bond-two MPO, without a dense state.

    Provide one Hermitian matrix to broadcast to every equal-dimension site,
    or one matrix per site, including heterogeneous qudits. Mode indices
    label the discrete Fourier basis on the ordered sites; no translation
    invariance of the state or the individual observables is assumed.

    For a mode q, QFI density is 4*||(O_q - <O_q>) psi||^2/n for normalized
    psi and O_q = sum_j exp(-iq*j) A_j. Opposite modes are reused. Work grows
    with the number of requested modes and actual tensor ranks, not 2**n.
    LPDO purification variance is NOT mixed-state SLD information.
    """
    if not isinstance(state, TensorTrainState):
        raise ValidationError("Pure-state momentum QFI requires a TensorTrainState.")
    n = state.n_sites
    budget = budget_bytes(max_memory_mb)
    dims = state.phys_dims
    # Allow local eigensolvers, a bond-two MPO, result bookkeeping and the
    # full input MPS before any local operator conversions or eigensolves.
    local_size = sum(d * d for d in dims)
    extras = 256 * n + 16 * local_size + 128 * max(d * d for d in dims)
    require_bytes(state_bytes(state.cores) + extras + 64 * local_size, budget, "Momentum QFI")
    indices = _modes(n, modes)
    if isinstance(generators, np.ndarray) and generators.ndim == 2:
        generators = (generators,) * n
    if len(generators) != n:
        raise ValidationError("Provide one generator per site, or one shared matrix.")
    matrices, width = _normalized_generators(generators, dims)

    cache = {}
    values = []
    for mode in indices:
        key = min(mode, (-mode) % n)
        if key not in cache:
            mpo = _fourier_mpo(matrices, key)
            _, variance = state.operator_moments(
                mpo,
                max_memory_mb=(budget - extras) / (1024**2),
                factorization_device=factorization_device,
            )
            cache[key] = 4.0 * variance / n
            del mpo
        values.append(cache[key])
    return _result(n, indices, width, values, "pure_mps")


def momentum_qfi_from_local_qfim(
    qfim: np.ndarray,
    *,
    spectral_width: float,
    modes: Sequence[int] | None = None,
    max_memory_mb: float | None = None,
) -> MomentumQFIResult:
    """Fourier-resolve an exact SLD-QFIM in local unitary generator coordinates.

    Coordinate j must be the derivative -i[A_j, rho], with Hermitian A_j
    acting exclusively on site j. spectral_width is the largest local
    spectral width. A generic network parameter QFIM or a purification
    covariance is not sufficient. These semantic conditions are the
    caller's responsibility. The supplied n-by-n QFIM is not recomputed.
    """
    raw = np.asarray(qfim)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or not raw.shape[0]:
        raise ValidationError("Local QFIM must be a nonempty square matrix.")
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValidationError("Local SLD-QFIM must be real.")
    n = raw.shape[0]
    width = float(spectral_width)
    if not math.isfinite(width) or width < 0.0:
        raise ValidationError("spectral_width must be finite and nonnegative.")
    require_bytes(
        raw.nbytes + 96 * n * n + 256 * n, budget_bytes(max_memory_mb), "Local QFIM spectrum"
    )
    indices = _modes(n, modes)
    if not np.all(np.isfinite(raw)):
        raise ValidationError("Local QFIM must be finite.")
    if width == 0.0:
        if np.any(raw):
            raise ValidationError("Zero generator width requires a zero QFIM.")
        return _result(n, indices, 0.0, np.zeros(len(indices)), "local_sld_qfim")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f = np.asarray(raw, dtype=np.float64) / width / width
    tol = 128 * np.finfo(np.float64).eps * n
    if (
        not np.all(np.isfinite(f))
        or np.max(np.abs(f)) > 1.0 + tol
        or not np.allclose(f, f.T, atol=tol, rtol=0.0)
    ):
        raise ValidationError("QFIM must be symmetric and respect the local spectral width.")
    f = 0.5 * (f + f.T)
    if np.linalg.eigvalsh(f)[0] < -tol * n:
        raise ValidationError("QFIM must be positive semidefinite.")

    # Sum entries along cyclic diagonals, then FFT. This obtains all modes
    # using O(n) extra space, without materializing the Fourier matrix.
    lags = np.empty(n, dtype=np.float64)
    lags[0] = np.trace(f)
    for d in range(1, n):
        lags[d] = np.trace(f, offset=d) + np.trace(f, offset=d - n)
    density = np.fft.fft(lags).real / n
    return _result(n, indices, width, density[list(indices)], "local_sld_qfim")
