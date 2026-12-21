"""Ansatz Expressibility, Haar Frame Potential & Meyer-Wallach Entangling Capability.

Grounded in Sim, Johnson & Aspuru-Guzik (Adv. Quantum Technol. 2, 1900070, 2019):
provides rigorous, quantitative diagnostics for parameterized quantum circuits
before training on both dense statevector (vectorized NumPy / C99-accelerated)
and scalable MPS tensor-network backends:

- ``meyer_wallach_entanglement`` and ``meyer_wallach_entanglement_batch``: exact
  global multipartite entanglement measure Q(|psi>) = (2/n) sum_k (1 - Tr(rho_k^2))
  in [0, 1], computed in O(n * 2^n) via zero-copy axis views or the compiled C99
  ``meyer_wallach_purity_batch`` kernel.
- ``pairwise_fidelity_matrix``: all-pairs statevector fidelity matrix
  F_{ij} = |<psi_i|psi_j>|^2 evaluated via a single BLAS Gram matrix product.
- ``mps_meyer_wallach_entanglement``: exact O(n * chi^3) Meyer-Wallach entanglement
  computed directly from 1-site mixed-canonical MPS reduced density matrices
  rho_k without ever materializing a 2^n statevector.
- ``haar_fidelity_bin_probs``: exact integrated Haar fidelity distribution
  P_Haar([a, b]) = (1 - a)^(2^n - 1) - (1 - b)^(2^n - 1).
- ``expressibility_kl``: computes D_KL(P_PQC(F) || P_Haar(F)), empirical 2nd-order
  frame potential F^(2) vs the exact Haar 2-design bound 2 / (d (d + 1)), and
  entangling capability (mean and std of Meyer-Wallach Q) on ``backend="dense"``
  or ``backend="mps"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._random import resolve_seed
from ..errors import ValidationError
from ..ir.core import Circuit
from ..sim.dense import statevector

_C99_MEYER_WALLACH_LOADED = False
_C99_MEYER_WALLACH = None
_C99_FUBINI_STUDY_LOADED = False
_C99_FUBINI_STUDY = None

_MAX_BATCH_BYTES = 64 * 1024 * 1024


def _get_c99_meyer_wallach():
    global _C99_MEYER_WALLACH_LOADED, _C99_MEYER_WALLACH
    if not _C99_MEYER_WALLACH_LOADED:
        try:
            from ..sim import _cpu_kernels

            _C99_MEYER_WALLACH = getattr(_cpu_kernels, "meyer_wallach_purity_batch", None)
        except Exception:
            _C99_MEYER_WALLACH = None
        _C99_MEYER_WALLACH_LOADED = True
    return _C99_MEYER_WALLACH


def _get_c99_fubini_study():
    global _C99_FUBINI_STUDY_LOADED, _C99_FUBINI_STUDY
    if not _C99_FUBINI_STUDY_LOADED:
        try:
            from ..sim import _cpu_kernels

            _C99_FUBINI_STUDY = getattr(_cpu_kernels, "fubini_study_gram", None)
        except Exception:
            _C99_FUBINI_STUDY = None
        _C99_FUBINI_STUDY_LOADED = True
    return _C99_FUBINI_STUDY


@dataclass(frozen=True)
class ExpressibilityReport:
    """Quantitative expressibility and entangling-capability diagnostics for a PQC."""

    num_qubits: int
    num_params: int
    num_pairs: int
    kl_divergence: float
    mean_meyer_wallach: float
    std_meyer_wallach: float
    frame_potential: float
    haar_frame_potential: float
    frame_potential_gap: float
    backend: str = "dense"

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": int(self.num_qubits),
            "num_params": int(self.num_params),
            "num_pairs": int(self.num_pairs),
            "kl_divergence": float(self.kl_divergence),
            "mean_meyer_wallach": float(self.mean_meyer_wallach),
            "std_meyer_wallach": float(self.std_meyer_wallach),
            "frame_potential": float(self.frame_potential),
            "haar_frame_potential": float(self.haar_frame_potential),
            "frame_potential_gap": float(self.frame_potential_gap),
            "backend": str(self.backend),
        }


def meyer_wallach_entanglement(state: np.ndarray) -> float:
    """Compute the exact Meyer-Wallach global entanglement measure Q(|psi>) in [0, 1].

    Uses Brennen's (2003) exact identity:
        Q(|psi>) = 2 * (1 - (1/n) * sum_{k=0}^{n-1} Tr(rho_k^2)),
    where rho_k = Tr_{j != k}(|psi><psi|) is the 2x2 reduced density matrix of qubit k.
    For product states Q = 0; for Bell / GHZ states Q = 1.
    """
    psi = np.ascontiguousarray(state, dtype=np.complex128).reshape(-1)
    dim = psi.size
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValidationError(f"state must have length 2^n with n >= 1, got {dim}.")
    abs2 = psi.real * psi.real + psi.imag * psi.imag
    norm_sq = float(abs2.sum())
    if not math.isfinite(norm_sq) or norm_sq <= 1e-30:
        raise ValidationError("state must have finite nonzero norm.")
    n_qubits = dim.bit_length() - 1
    if n_qubits == 1:
        return 0.0

    c_fn = _get_c99_meyer_wallach()
    if c_fn is not None:
        out = np.empty(1, dtype=np.float64)
        c_fn(psi, out, True)
        return float(out[0])

    if norm_sq > 1e100 or norm_sq < 1e-100:
        psi = psi / math.sqrt(norm_sq)
        abs2 = psi.real * psi.real + psi.imag * psi.imag
        norm_sq = float(abs2.sum())

    psi_c = psi.conj()
    purity_sum = 0.0
    for k in range(n_qubits):
        left = 1 << k
        right = 1 << (n_qubits - 1 - k)
        p00 = float(abs2.reshape(left, 2, right)[:, 0, :].sum())
        p11 = norm_sq - p00
        v = psi.reshape(1, left, 2, right)
        vc = psi_c.reshape(1, left, 2, right)
        p01 = complex(np.einsum("ijk,ijk->i", v[:, :, 0, :], vc[:, :, 1, :])[0])
        purity_sum += p00 * p00 + p11 * p11 + 2.0 * (p01.real * p01.real + p01.imag * p01.imag)

    purity_avg = (purity_sum / (norm_sq * norm_sq)) / float(n_qubits)
    q_val = 2.0 * (1.0 - purity_avg)
    return float(np.clip(q_val, 0.0, 1.0))


def meyer_wallach_entanglement_batch(states: np.ndarray) -> np.ndarray:
    """Compute exact Meyer-Wallach global entanglement Q(|psi_b>) for a batch of states.

    Accepts a 2D array of shape ``(B, 2^n)`` and evaluates all ``B`` entanglements
    in O(B * n * 2^n) using L2-tiled zero-copy reshaped views (or the compiled C99
    ``meyer_wallach_purity_batch`` kernel when available).
    """
    arr = np.ascontiguousarray(states, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValidationError(f"states must be a 2D array of shape (B, 2^n), got ndim={arr.ndim}.")
    batch_size, dim = arr.shape
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValidationError(f"state dimension must be 2^n with n >= 1, got {dim}.")
    if batch_size == 0:
        return np.empty(0, dtype=np.float64)

    n_qubits = dim.bit_length() - 1
    c_fn = _get_c99_meyer_wallach()
    if c_fn is not None and n_qubits >= 2:
        norm_sq_check = np.einsum("ij,ij->i", arr.real, arr.real) + np.einsum(
            "ij,ij->i", arr.imag, arr.imag
        )
        if not np.all(np.isfinite(norm_sq_check)) or np.any(norm_sq_check <= 1e-30):
            raise ValidationError("all states must have finite nonzero norm.")
        out = np.empty(batch_size, dtype=np.float64)
        c_fn(arr, out, True)
        return out

    if n_qubits == 1:
        norm_sq_check = np.einsum("ij,ij->i", arr.real, arr.real) + np.einsum(
            "ij,ij->i", arr.imag, arr.imag
        )
        if not np.all(np.isfinite(norm_sq_check)) or np.any(norm_sq_check <= 1e-30):
            raise ValidationError("all states must have finite nonzero norm.")
        return np.zeros(batch_size, dtype=np.float64)

    out = np.empty(batch_size, dtype=np.float64)
    tile = max(1, min(batch_size, 65536 // max(dim, 1)))
    if tile == 1 and batch_size >= 4 and dim <= 4096:
        tile = min(batch_size, 4)

    inv_n = 1.0 / float(n_qubits)
    for start in range(0, batch_size, tile):
        end = min(start + tile, batch_size)
        st = arr[start:end]
        bt = end - start
        abs2 = st.real * st.real + st.imag * st.imag
        norm_sq = abs2.sum(axis=1)
        if not np.all(np.isfinite(norm_sq)) or np.any(norm_sq <= 1e-30):
            raise ValidationError("all states must have finite nonzero norm.")

        extreme = (norm_sq > 1e100) | (norm_sq < 1e-100)
        if np.any(extreme):
            st = st / np.sqrt(norm_sq)[:, None]
            abs2 = st.real * st.real + st.imag * st.imag
            norm_sq = abs2.sum(axis=1)

        sct = st.conj()
        purity_sum = np.zeros(bt, dtype=np.float64)
        for k in range(n_qubits):
            left = 1 << k
            right = 1 << (n_qubits - 1 - k)
            p00 = abs2.reshape(bt, left, 2, right)[:, :, 0, :].sum(axis=(1, 2))
            p11 = norm_sq - p00
            v = st.reshape(bt, left, 2, right)
            vc = sct.reshape(bt, left, 2, right)
            a = v[:, :, 0, :]
            bc = vc[:, :, 1, :]
            if left == 1:
                p01 = np.einsum("ij,ij->i", a[:, 0, :], bc[:, 0, :])
            elif right == 1:
                p01 = np.einsum("ij,ij->i", a[:, :, 0], bc[:, :, 0])
            else:
                p01 = np.einsum("ijk,ijk->i", a, bc)
            purity_sum += p00 * p00 + p11 * p11 + 2.0 * (p01.real * p01.real + p01.imag * p01.imag)

        purity_sum /= norm_sq * norm_sq
        out[start:end] = np.clip(2.0 * (1.0 - purity_sum * inv_n), 0.0, 1.0)
    return out


def pairwise_fidelity_matrix(states: np.ndarray) -> np.ndarray:
    """Compute the full pairwise fidelity matrix F_{ij} = |<psi_i|psi_j>|^2 via BLAS GEMM."""
    arr = np.ascontiguousarray(states, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValidationError(f"states must be a 2D array of shape (B, d), got ndim={arr.ndim}.")
    batch_size, dim = arr.shape
    if dim < 1:
        raise ValidationError(f"state dimension must be >= 1, got {dim}.")
    if batch_size == 0:
        return np.empty((0, 0), dtype=np.float64)

    norms = np.sqrt(
        np.einsum("ij,ij->i", arr.real, arr.real) + np.einsum("ij,ij->i", arr.imag, arr.imag)
    )
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-15):
        raise ValidationError("all states must have finite nonzero norm.")
    unit = arr / norms[:, None]
    gram = unit @ unit.conj().T
    fidelities = gram.real * gram.real + gram.imag * gram.imag
    return np.clip(fidelities, 0.0, 1.0)


def mps_meyer_wallach_entanglement(sites: list[np.ndarray]) -> float:
    """Compute exact Meyer-Wallach global entanglement Q(|psi>) directly from MPS tensors.

    Sweeps the orthogonality center across all n sites via thin QR decompositions in
    O(n * chi^3) so that at each site k the exact 2x2 reduced density matrix is simply
    ``rho_k = einsum("lsr,ltr->st", A_k, conj(A_k))`` with zero 2^n statevector memory.
    """
    n_qubits = len(sites)
    if n_qubits <= 1:
        return 0.0
    from ..sim._mps import _move_center

    work = [np.asarray(t, dtype=np.complex128).copy() for t in sites]
    # Bring to strict right-canonical form with orthogonality center at site 0
    for k in range(n_qubits - 1, 0, -1):
        _move_center(work, k, k - 1)

    purity_sum = 0.0
    for k in range(n_qubits):
        if k > 0:
            _move_center(work, k - 1, k)
        a_k = work[k]  # (chi_l, 2, chi_r)
        a0 = a_k[:, 0, :]
        a1 = a_k[:, 1, :]
        p00 = float(np.einsum("ij,ij->", a0.real, a0.real) + np.einsum("ij,ij->", a0.imag, a0.imag))
        p11 = float(np.einsum("ij,ij->", a1.real, a1.real) + np.einsum("ij,ij->", a1.imag, a1.imag))
        tr = p00 + p11
        if tr <= 1e-30 or not math.isfinite(tr):
            return 0.0
        p01 = complex(np.einsum("ij,ij->", a0, a1.conj()))
        purity_k = (p00 * p00 + p11 * p11 + 2.0 * (p01.real * p01.real + p01.imag * p01.imag)) / (
            tr * tr
        )
        purity_sum += purity_k

    q_val = 2.0 * (1.0 - purity_sum / float(n_qubits))
    return float(np.clip(q_val, 0.0, 1.0))


def _evolve_mps_canonical(circuit: Circuit, max_bond_dimension: int) -> list[np.ndarray]:
    """Evolve a bound unitary circuit on MPS in fixed canonical wire order (0..n-1)."""
    from ..compute.kernel import get_compute_kernel
    from ..sim._mps import _move_center, _routed, _two_site
    from ..sim.dense import _FIXED, _gate_matrix, _TensorOps

    n_qubits = int(circuit.num_qubits)
    order = list(range(n_qubits))
    sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n_qubits)]
    ops = _TensorOps()
    kernel = get_compute_kernel()
    center = 0
    for gate, wires in _routed(circuit, order):
        matrix = (
            _FIXED["swap"]
            if gate is None
            else _gate_matrix(
                gate.name,
                tuple(v.evaluate({}) for v in gate.params),
                ops,
                gate.matrix,
            )
        )
        if len(wires) == 1:
            q = wires[0]
            sites[q] = kernel.einsum("st,atb->asb", matrix, sites[q])
        else:
            _move_center(sites, center, min(wires))
            center = min(wires) + 1
            _two_site(sites, wires, matrix, max_bond_dimension, None)
    swap_mat = _FIXED["swap"]
    for target in range(n_qubits):
        pos = order.index(target)
        while pos > target:
            _move_center(sites, center, pos - 1)
            center = pos
            _two_site(sites, (pos - 1, pos), swap_mat, max_bond_dimension, None)
            order[pos - 1], order[pos] = order[pos], order[pos - 1]
            pos -= 1
    return sites


def haar_fidelity_bin_probs(num_qubits: int, num_bins: int = 75) -> np.ndarray:
    """Exact integrated Haar-random fidelity probabilities over uniform bins in [0, 1].

    For Hilbert space dimension d = 2^n, P_Haar(F) = (d - 1)(1 - F)^(d - 2),
    so the exact integral over [a, b] is (1 - a)^(d - 1) - (1 - b)^(d - 1).
    """
    if (
        isinstance(num_qubits, (bool, np.bool_))
        or not isinstance(num_qubits, (int, np.integer))
        or int(num_qubits) < 1
    ):
        raise ValidationError("num_qubits must be an integer >= 1.")
    if (
        isinstance(num_bins, (bool, np.bool_))
        or not isinstance(num_bins, (int, np.integer))
        or int(num_bins) < 2
    ):
        raise ValidationError("num_bins must be an integer >= 2.")
    n_q = int(num_qubits)
    edges = np.linspace(0.0, 1.0, int(num_bins) + 1, dtype=np.float64)
    # Exact survival function S(F) = (1 - F)^(d - 1) in log-space to avoid float overflow
    if n_q > 1000:
        surv = np.zeros_like(edges)
        surv[0] = 1.0
    else:
        d_minus_1 = float((1 << n_q) - 1)
        surv = np.zeros_like(edges)
        surv[0] = 1.0
        interior = edges[1:-1]
        surv[1:-1] = np.exp(d_minus_1 * np.log1p(-interior))
    probs = surv[:-1] - surv[1:]
    probs = np.maximum(probs, 0.0)
    return probs / float(np.sum(probs))


def _fast_unit_histogram(values: np.ndarray, num_bins: int) -> np.ndarray:
    """Fast exact uniform-bin histogram on [0.0, 1.0] via np.bincount."""
    idx = np.floor(values * float(num_bins)).astype(np.intp)
    np.clip(idx, 0, num_bins - 1, out=idx)
    return np.bincount(idx, minlength=num_bins)


def expressibility_kl(
    circuit: Circuit,
    *,
    num_pairs: int = 256,
    num_bins: int = 75,
    seed: int | None = None,
    backend: str = "dense",
    max_bond_dimension: int = 32,
) -> ExpressibilityReport:
    """Estimate ansatz expressibility D_KL(P_PQC || P_Haar), frame potential, and Meyer-Wallach Q.

    Supports both ``backend="dense"`` (batched statevector sampling with vectorized
    paired fidelities and O(n * 2^n) Meyer-Wallach evaluation) and ``backend="mps"``
    (exact O(n * chi^3) MPS overlaps and 1-site RDM Meyer-Wallach Q for large-qubit
    tensor-network ansatz diagnostics).
    """
    seed = resolve_seed(seed)
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if (
        isinstance(num_pairs, (bool, np.bool_))
        or not isinstance(num_pairs, (int, np.integer))
        or int(num_pairs) < 4
    ):
        raise ValidationError("num_pairs must be an integer >= 4.")
    if (
        isinstance(num_bins, (bool, np.bool_))
        or not isinstance(num_bins, (int, np.integer))
        or int(num_bins) < 2
    ):
        raise ValidationError("num_bins must be an integer >= 2.")
    if backend not in {"dense", "mps"}:
        raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
    if (
        isinstance(max_bond_dimension, (bool, np.bool_))
        or not isinstance(max_bond_dimension, (int, np.integer))
        or int(max_bond_dimension) < 1
    ):
        raise ValidationError("max_bond_dimension must be an integer >= 1.")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or int(seed) < 0
    ):
        raise ValidationError("seed must be a non-negative integer.")

    n_pairs = int(num_pairs)
    n_bins = int(num_bins)
    n_qubits = int(circuit.num_qubits)
    param_names = tuple(circuit.parameters)
    n_params = len(param_names)

    rng = np.random.default_rng(int(seed))
    fidelities = np.empty(n_pairs, dtype=np.float64)
    mw_values = np.empty(2 * n_pairs, dtype=np.float64)

    if backend == "mps":
        from ..sim._mps import _mps_inner_product

        chi = int(max_bond_dimension)
        if n_params == 0:
            s0 = _evolve_mps_canonical(circuit, chi)
            ov = complex(_mps_inner_product(s0, s0))
            fidelities.fill(float(np.clip((ov.real * ov.real) + (ov.imag * ov.imag), 0.0, 1.0)))
            mw_values.fill(mps_meyer_wallach_entanglement(s0))
        else:
            thetas = rng.uniform(0.0, 2.0 * math.pi, size=(2 * n_pairs, n_params))
            for i in range(n_pairs):
                th1 = thetas[2 * i]
                th2 = thetas[2 * i + 1]
                b1 = {name: float(v) for name, v in zip(param_names, th1, strict=False)}
                b2 = {name: float(v) for name, v in zip(param_names, th2, strict=False)}
                s1 = _evolve_mps_canonical(circuit.bind(b1), chi)
                s2 = _evolve_mps_canonical(circuit.bind(b2), chi)
                ov = complex(_mps_inner_product(s1, s2))
                fidelities[i] = float(np.clip((ov.real * ov.real) + (ov.imag * ov.imag), 0.0, 1.0))
                mw_values[2 * i] = mps_meyer_wallach_entanglement(s1)
                mw_values[2 * i + 1] = mps_meyer_wallach_entanglement(s2)
    else:
        dim = 1 << n_qubits
        if n_params == 0:
            psi0 = np.asarray(statevector(circuit, backend="numpy"), dtype=np.complex128).reshape(
                -1
            )
            ov = complex(np.vdot(psi0, psi0))
            fidelities.fill(float(np.clip((ov.real * ov.real) + (ov.imag * ov.imag), 0.0, 1.0)))
            mw_values.fill(meyer_wallach_entanglement(psi0))
        else:
            thetas = rng.uniform(0.0, 2.0 * math.pi, size=(2 * n_pairs, n_params))
            bytes_per_pair = 2 * dim * 16
            chunk_pairs = max(1, min(n_pairs, _MAX_BATCH_BYTES // max(bytes_per_pair, 1)))
            for p0 in range(0, n_pairs, chunk_pairs):
                p1 = min(p0 + chunk_pairs, n_pairs)
                k = p1 - p0
                sub = thetas[2 * p0 : 2 * p1]
                bind_chunk = {name: sub[:, j] for j, name in enumerate(param_names)}
                states = np.asarray(
                    statevector(
                        circuit,
                        bindings=bind_chunk,
                        batch_shape=(2 * k,),
                        backend="numpy",
                    ),
                    dtype=np.complex128,
                ).reshape(2 * k, dim)
                s1 = states[0::2]
                s2 = states[1::2]
                ov = np.einsum("ij,ij->i", s1.conj(), s2)
                fidelities[p0:p1] = np.clip(ov.real * ov.real + ov.imag * ov.imag, 0.0, 1.0)
                mw_values[2 * p0 : 2 * p1] = meyer_wallach_entanglement_batch(states)

    counts = _fast_unit_histogram(fidelities, n_bins)
    p_pqc = counts.astype(np.float64) / float(n_pairs)
    p_haar = haar_fidelity_bin_probs(n_qubits, num_bins=n_bins)

    # Exact KL divergence with safe floor only where p_pqc > 0
    mask = p_pqc > 0.0
    kl = float(np.sum(p_pqc[mask] * np.log(p_pqc[mask] / np.maximum(p_haar[mask], 1e-300))))
    kl = max(0.0, kl)

    d = float(1 << n_qubits)
    haar_fp = 2.0 / (d * (d + 1.0))
    emp_fp = float(np.mean(fidelities * fidelities))
    gap = emp_fp - haar_fp

    return ExpressibilityReport(
        num_qubits=n_qubits,
        num_params=n_params,
        num_pairs=n_pairs,
        kl_divergence=kl,
        mean_meyer_wallach=float(np.mean(mw_values)),
        std_meyer_wallach=float(np.std(mw_values)),
        frame_potential=emp_fp,
        haar_frame_potential=haar_fp,
        frame_potential_gap=gap,
        backend=backend,
    )


@dataclass(frozen=True)
class EffectiveDimensionReport:
    """Abbas et al. (Nature Computational Science, 2021) Quantum Effective Dimension report."""

    num_qubits: int
    num_params: int
    num_samples: int
    gamma: float
    dataset_sizes: tuple[int, ...]
    effective_dimensions: tuple[float, ...]
    normalized_effective_dimensions: tuple[float, ...]
    mean_qfi_rank: float
    mean_qfi_trace: float
    backend: str = "dense"

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": int(self.num_qubits),
            "num_params": int(self.num_params),
            "num_samples": int(self.num_samples),
            "gamma": float(self.gamma),
            "dataset_sizes": list(self.dataset_sizes),
            "effective_dimensions": list(self.effective_dimensions),
            "normalized_effective_dimensions": list(self.normalized_effective_dimensions),
            "mean_qfi_rank": float(self.mean_qfi_rank),
            "mean_qfi_trace": float(self.mean_qfi_trace),
            "backend": str(self.backend),
        }


def quantum_effective_dimension(
    circuit: Circuit,
    *,
    dataset_sizes: tuple[int, ...] | list[int] = (100, 1000, 10000),
    num_samples: int = 16,
    gamma: float = 1.0,
    seed: int | None = None,
    backend: str = "dense",
    max_bond_dimension: int = 32,
    rank_tol: float = 1e-8,
    fd_eps: float = 1e-5,
) -> EffectiveDimensionReport:
    """Compute the Abbas et al. (2021) Quantum Effective Dimension from exact QFI spectra.

    Uses F(theta) = 4 * g_FS(theta) computed via batched statevector finite differences
    (or C99 ``fubini_study_gram`` when available) on ``backend="dense"`` or native
    ``mps_fubini_study_metric`` on ``backend="mps"``, with overflow-safe log-sum-exp
    evaluation of:
        d_{gamma, n} = 2 * log( (1/S) * sum_s sqrt(det(I + (gamma*n/(2*pi*log n)) * F_hat_s)) )
                       / log(gamma*n/(2*pi*log n))
    """
    seed = resolve_seed(seed)
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if (
        isinstance(num_samples, (bool, np.bool_))
        or not isinstance(num_samples, (int, np.integer))
        or int(num_samples) < 1
    ):
        raise ValidationError("num_samples must be an integer >= 1.")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not math.isfinite(float(gamma))
        or float(gamma) <= 0.0
        or float(gamma) > 1.0
    ):
        raise ValidationError("gamma must be finite in (0, 1].")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or int(seed) < 0
    ):
        raise ValidationError("seed must be a non-negative integer.")
    if backend not in {"dense", "mps"}:
        raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
    if (
        isinstance(max_bond_dimension, (bool, np.bool_))
        or not isinstance(max_bond_dimension, (int, np.integer))
        or int(max_bond_dimension) < 1
    ):
        raise ValidationError("max_bond_dimension must be an integer >= 1.")
    if (
        isinstance(rank_tol, (bool, np.bool_))
        or not isinstance(rank_tol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(rank_tol))
        or float(rank_tol) < 0.0
    ):
        raise ValidationError("rank_tol must be finite and >= 0.")
    if (
        isinstance(fd_eps, (bool, np.bool_))
        or not isinstance(fd_eps, (int, float, np.integer, np.floating))
        or not math.isfinite(float(fd_eps))
        or float(fd_eps) <= 0.0
    ):
        raise ValidationError("fd_eps must be finite and > 0.")
    raw_sizes = tuple(dataset_sizes)
    if not raw_sizes or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 10
        for n in raw_sizes
    ):
        raise ValidationError("dataset_sizes must be a non-empty sequence of integers >= 10.")
    n_list = tuple(int(n) for n in raw_sizes)

    n_qubits = int(circuit.num_qubits)
    param_names = tuple(circuit.parameters)
    d_params = len(param_names)
    n_samp = int(num_samples)
    g_val = float(gamma)

    if d_params == 0:
        zeros = tuple(0.0 for _ in n_list)
        return EffectiveDimensionReport(
            num_qubits=n_qubits,
            num_params=0,
            num_samples=n_samp,
            gamma=g_val,
            dataset_sizes=n_list,
            effective_dimensions=zeros,
            normalized_effective_dimensions=zeros,
            mean_qfi_rank=0.0,
            mean_qfi_trace=0.0,
            backend=backend,
        )

    rng = np.random.default_rng(int(seed))
    thetas = rng.uniform(0.0, 2.0 * math.pi, size=(n_samp, d_params))
    f_mats = np.empty((n_samp, d_params, d_params), dtype=np.float64)

    if backend == "mps":
        from ..sim._mps import mps_fubini_study_metric

        for s_idx in range(n_samp):
            th = thetas[s_idx]
            bind = {name: float(v) for name, v in zip(param_names, th, strict=False)}
            g_fs = np.asarray(
                mps_fubini_study_metric(
                    circuit, bind, param_names, max_bond_dimension=int(max_bond_dimension)
                ),
                dtype=np.float64,
            )
            f_mats[s_idx] = 2.0 * (g_fs + g_fs.T)
    else:
        c_fs = _get_c99_fubini_study()
        dim = 1 << n_qubits
        eps = float(fd_eps)
        inv_2eps = 0.5 / eps
        stride_per_sample = 1 + 2 * d_params
        bytes_per_sample = stride_per_sample * dim * 16
        chunk_samples = max(1, min(n_samp, _MAX_BATCH_BYTES // max(bytes_per_sample, 1)))

        # Prebuild shift template of shape (1 + 2*P, P)
        shifts = np.zeros((stride_per_sample, d_params), dtype=np.float64)
        idx_p = np.arange(d_params)
        shifts[1 + idx_p, idx_p] = eps
        shifts[1 + d_params + idx_p, idx_p] = -eps

        for s0 in range(0, n_samp, chunk_samples):
            s1 = min(s0 + chunk_samples, n_samp)
            cs = s1 - s0
            grid = (thetas[s0:s1, None, :] + shifts[None, :, :]).reshape(
                cs * stride_per_sample, d_params
            )
            bind_chunk = {name: grid[:, j] for j, name in enumerate(param_names)}
            sv = np.asarray(
                statevector(
                    circuit,
                    bindings=bind_chunk,
                    batch_shape=(cs * stride_per_sample,),
                    backend="numpy",
                ),
                dtype=np.complex128,
            ).reshape(cs, stride_per_sample, dim)

            psi = sv[:, 0, :]
            dpsi = (sv[:, 1 : 1 + d_params, :] - sv[:, 1 + d_params :, :]) * inv_2eps
            if c_fs is not None:
                for local_i in range(cs):
                    g_fs = np.empty((d_params, d_params), dtype=np.float64)
                    c_fs(
                        np.ascontiguousarray(psi[local_i]),
                        np.ascontiguousarray(dpsi[local_i]),
                        g_fs,
                        True,
                    )
                    f_mats[s0 + local_i] = 4.0 * g_fs
            else:
                ov = np.einsum("spd,sd->sp", dpsi, psi.conj())
                gram = np.matmul(dpsi.conj(), np.swapaxes(dpsi, -1, -2))
                g_fs = np.real(gram - ov.conj()[:, :, None] * ov[:, None, :])
                f_mats[s0:s1] = 2.0 * (g_fs + np.swapaxes(g_fs, -1, -2))

    evals = np.linalg.eigvalsh(f_mats)  # (n_samp, d_params)
    pos_evals = np.maximum(evals, 0.0)
    mean_rank = float(np.mean(np.sum(evals > rank_tol, axis=1)))
    mean_trace = float(np.mean(np.sum(pos_evals, axis=1)))
    eff_dims: list[float] = []
    norm_eff_dims: list[float] = []

    if mean_trace <= 1e-15:
        eff_dims = [0.0 for _ in n_list]
        norm_eff_dims = [0.0 for _ in n_list]
    else:
        scale_f = float(d_params) / mean_trace
        scaled_eigs = scale_f * pos_evals
        for n_val in n_list:
            kappa = (g_val * float(n_val)) / (2.0 * math.pi * math.log(float(n_val)))
            half_log_dets = 0.5 * np.sum(np.log1p(kappa * scaled_eigs), axis=1)
            max_h = float(np.max(half_log_dets))
            log_mean = max_h + math.log(float(np.mean(np.exp(half_log_dets - max_h))))
            denom = math.log(kappa) if kappa > 1.0 else math.log1p(kappa)
            d_eff = (
                float(np.clip(2.0 * log_mean / denom, 0.0, float(d_params))) if denom > 0.0 else 0.0
            )
            eff_dims.append(d_eff)
            norm_eff_dims.append(d_eff / float(d_params))

    return EffectiveDimensionReport(
        num_qubits=n_qubits,
        num_params=d_params,
        num_samples=n_samp,
        gamma=g_val,
        dataset_sizes=n_list,
        effective_dimensions=tuple(eff_dims),
        normalized_effective_dimensions=tuple(norm_eff_dims),
        mean_qfi_rank=mean_rank,
        mean_qfi_trace=mean_trace,
        backend=backend,
    )


__all__ = [
    "EffectiveDimensionReport",
    "ExpressibilityReport",
    "quantum_effective_dimension",
    "expressibility_kl",
    "haar_fidelity_bin_probs",
    "meyer_wallach_entanglement",
    "meyer_wallach_entanglement_batch",
    "mps_meyer_wallach_entanglement",
    "pairwise_fidelity_matrix",
]
