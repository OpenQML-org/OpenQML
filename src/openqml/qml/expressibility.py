"""Ansatz Expressibility, Haar Frame Potential & Meyer-Wallach Entangling Capability.

Grounded in Sim, Johnson & Aspuru-Guzik (Adv. Quantum Technol. 2, 1900070, 2019):
provides rigorous, quantitative diagnostics for parameterized quantum circuits
before training on both dense statevector (C99-accelerated) and scalable MPS
tensor-network backends:

- ``meyer_wallach_entanglement``: exact global multipartite entanglement measure
  Q(|psi>) = (2/n) sum_k (1 - Tr(rho_k^2)) in [0, 1], accelerated by the compiled
  C99 ``meyer_wallach_purity_batch`` kernel in O(n * 2^n) with zero scratch
  tensor reshaping.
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

from ..errors import ValidationError
from ..ir.core import Circuit
from ..sim.dense import statevector


def _get_c99_meyer_wallach():
    try:
        from ..sim import _cpu_kernels

        return getattr(_cpu_kernels, "meyer_wallach_purity_batch", None)
    except Exception:
        return None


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
    norm_sq = float(np.vdot(psi, psi).real)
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

    psi = psi / math.sqrt(norm_sq)
    tensor = psi.reshape((2,) * n_qubits)
    purity_sum = 0.0
    for k in range(n_qubits):
        # Move qubit k to axis 0, flatten remaining n-1 qubits into columns -> (2, 2^(n-1))
        mat = np.moveaxis(tensor, k, 0).reshape(2, -1)
        rho_k = mat @ mat.conj().T  # exact 2x2 reduced density matrix
        purity_k = float(np.real(np.sum(rho_k * rho_k.T)))
        purity_sum += purity_k
    q_val = 2.0 * (1.0 - purity_sum / float(n_qubits))
    return float(np.clip(q_val, 0.0, 1.0))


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
        rho_k = np.einsum("lsr,ltr->st", a_k, a_k.conj())
        tr = float(np.real(rho_k[0, 0] + rho_k[1, 1]))
        if tr <= 1e-30 or not math.isfinite(tr):
            return 0.0
        rho_k = rho_k / tr
        purity_k = float(np.real(np.sum(rho_k * rho_k.T)))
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


def expressibility_kl(
    circuit: Circuit,
    *,
    num_pairs: int = 256,
    num_bins: int = 75,
    seed: int = 0,
    backend: str = "dense",
    max_bond_dimension: int = 32,
) -> ExpressibilityReport:
    """Estimate ansatz expressibility D_KL(P_PQC || P_Haar), frame potential, and Meyer-Wallach Q.

    Supports both ``backend="dense"`` (batched C99 ``meyer_wallach_purity_batch``) and
    ``backend="mps"`` (exact O(n * chi^3) MPS overlaps and 1-site RDM Meyer-Wallach Q
    for large-qubit tensor-network ansatz diagnostics).
    """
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
        for i in range(n_pairs):
            th1 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
            th2 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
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
        all_states = np.empty((2 * n_pairs, dim), dtype=np.complex128)
        for i in range(n_pairs):
            th1 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
            th2 = rng.uniform(0.0, 2.0 * math.pi, size=n_params)
            b1 = {name: float(v) for name, v in zip(param_names, th1, strict=False)}
            b2 = {name: float(v) for name, v in zip(param_names, th2, strict=False)}
            psi1 = np.asarray(statevector(circuit.bind(b1)), dtype=np.complex128).reshape(-1)
            psi2 = np.asarray(statevector(circuit.bind(b2)), dtype=np.complex128).reshape(-1)
            all_states[2 * i] = psi1
            all_states[2 * i + 1] = psi2
            ov = complex(np.vdot(psi1, psi2))
            fidelities[i] = float(np.clip((ov.real * ov.real) + (ov.imag * ov.imag), 0.0, 1.0))

        c_fn = _get_c99_meyer_wallach()
        if c_fn is not None and n_qubits >= 2:
            c_fn(all_states, mw_values, True)
        else:
            for idx in range(2 * n_pairs):
                mw_values[idx] = meyer_wallach_entanglement(all_states[idx])

    counts, _ = np.histogram(fidelities, bins=n_bins, range=(0.0, 1.0))
    p_pqc = counts.astype(np.float64) / float(n_pairs)
    p_haar = haar_fidelity_bin_probs(n_qubits, num_bins=n_bins)

    # Exact KL divergence with safe floor only where p_pqc > 0
    mask = p_pqc > 0.0
    kl = float(np.sum(p_pqc[mask] * np.log(p_pqc[mask] / np.maximum(p_haar[mask], 1e-300))))
    kl = max(0.0, kl)

    d = float(1 << n_qubits)
    haar_fp = 2.0 / (d * (d + 1.0))
    emp_fp = float(np.mean(fidelities**2))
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
    seed: int = 0,
    backend: str = "dense",
    max_bond_dimension: int = 32,
    rank_tol: float = 1e-8,
    fd_eps: float = 1e-5,
) -> EffectiveDimensionReport:
    """Compute the Abbas et al. (2021) Quantum Effective Dimension from exact QFI spectra.

    Uses F(theta) = 4 * g_FS(theta) computed via the C99 ``fubini_study_gram`` kernel
    on ``backend="dense"`` or native ``mps_fubini_study_metric`` on ``backend="mps"``,
    with overflow-safe log-sum-exp evaluation of:
        d_{gamma, n} = 2 * log( (1/S) * sum_s sqrt(det(I + (gamma*n/(2*pi*log n)) * F_hat_s)) )
                       / log(gamma*n/(2*pi*log n))
    """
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
    qfi_mats: list[np.ndarray] = []
    ranks: list[int] = []
    traces: list[float] = []

    if backend == "mps":
        from ..sim._mps import mps_fubini_study_metric

        for _ in range(n_samp):
            th = rng.uniform(0.0, 2.0 * math.pi, size=d_params)
            bind = {name: float(v) for name, v in zip(param_names, th, strict=False)}
            g_fs = np.asarray(
                mps_fubini_study_metric(
                    circuit, bind, param_names, max_bond_dimension=int(max_bond_dimension)
                ),
                dtype=np.float64,
            )
            f_mat = 4.0 * 0.5 * (g_fs + g_fs.T)
            qfi_mats.append(f_mat)
            evals = np.linalg.eigvalsh(f_mat)
            ranks.append(int(np.sum(evals > rank_tol)))
            traces.append(float(np.sum(np.maximum(evals, 0.0))))
    else:
        try:
            from ..sim import _cpu_kernels

            c_fs = getattr(_cpu_kernels, "fubini_study_gram", None)
        except Exception:
            c_fs = None
        dim = 1 << n_qubits
        inv_2eps = 0.5 / float(fd_eps)
        for _ in range(n_samp):
            th = rng.uniform(0.0, 2.0 * math.pi, size=d_params)
            bind = {name: float(v) for name, v in zip(param_names, th, strict=False)}
            psi = np.ascontiguousarray(
                statevector(circuit.bind(bind)), dtype=np.complex128
            ).reshape(dim)
            dpsi = np.empty((d_params, dim), dtype=np.complex128)
            for j, name in enumerate(param_names):
                bp = dict(bind)
                bm = dict(bind)
                bp[name] = float(th[j] + fd_eps)
                bm[name] = float(th[j] - fd_eps)
                sv_p = np.asarray(statevector(circuit.bind(bp)), dtype=np.complex128).reshape(dim)
                sv_m = np.asarray(statevector(circuit.bind(bm)), dtype=np.complex128).reshape(dim)
                dpsi[j] = (sv_p - sv_m) * inv_2eps
            if c_fs is not None:
                g_fs = np.empty((d_params, d_params), dtype=np.float64)
                c_fs(psi, np.ascontiguousarray(dpsi), g_fs, True)
            else:
                ov = dpsi @ psi.conj()
                g_fs = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
                g_fs = 0.5 * (g_fs + g_fs.T)
            f_mat = 4.0 * g_fs
            qfi_mats.append(f_mat)
            evals = np.linalg.eigvalsh(f_mat)
            ranks.append(int(np.sum(evals > rank_tol)))
            traces.append(float(np.sum(np.maximum(evals, 0.0))))

    mean_trace = float(np.mean(traces))
    mean_rank = float(np.mean(ranks))
    eff_dims: list[float] = []
    norm_eff_dims: list[float] = []

    if mean_trace <= 1e-15:
        eff_dims = [0.0 for _ in n_list]
        norm_eff_dims = [0.0 for _ in n_list]
    else:
        scale_f = float(d_params) / mean_trace
        eigs_list = [np.maximum(np.linalg.eigvalsh(scale_f * fm), 0.0) for fm in qfi_mats]
        for n_val in n_list:
            kappa = (g_val * float(n_val)) / (2.0 * math.pi * math.log(float(n_val)))
            half_log_dets = np.array(
                [0.5 * float(np.sum(np.log1p(kappa * ev))) for ev in eigs_list], dtype=np.float64
            )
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
    "mps_meyer_wallach_entanglement",
]
