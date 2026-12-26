"""Barren plateau mitigation, contraction-controlled initialization, and DLA diagnostics (2024-2026
SOTA).

Grounded in:
- Ragone et al. (Nature Communications 2024, arXiv:2309.09342): Lie Algebraic Theory
  of Barren Plateaus.
- Larocca et al. (Nature Reviews Physics 2025, arXiv:2405.00781): Barren Plateaus in
  Variational Quantum Computing.
- Kulshrestha et al. (June 2026, arXiv:2606.18515): Exponentially many initializations
  to avoid barren plateaus (Theorems 1-3: contraction-controlled localized pockets).
- Grant et al. (Quantum 2019, arXiv:1903.05076): Identity-block initialization.
"""

from __future__ import annotations

import math

import numpy as np

from .config import BarrenPlateauReport
from .primitives import (
    I2,
    X,
    Y,
    Z,
    apply_hardware_efficient_to_state,
    kron_all,
    zero_state,
)


def small_angle_init(
    shape: tuple[int, ...],
    *,
    std: float,
    seed: int | None = None,
) -> np.ndarray:
    """Initialize PQC angles in a small Gaussian neighborhood around zero."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, std, size=shape)


def contraction_controlled_init(
    theta_anchor: np.ndarray,
    *,
    target_kappa: float,
    dist: str = "gaussian",
    seed: int | None = None,
) -> np.ndarray:
    """Contraction-controlled localized pocket initialization (Kulshrestha et al.,
    arXiv:2606.18515).

    Guarantees cumulative first-moment contraction prod_l kappa_l >= target_kappa in Omega(1)
    around a domain-informed warm-start anchor ``theta_anchor``, provably preserving
    Heisenberg-evolved operator gap xi_BP in Omega(target_kappa).
    """
    anchor = np.asarray(theta_anchor, dtype=np.float64)
    m_params = max(int(anchor.size), 1)
    kappa = float(np.clip(target_kappa, 1e-3, 0.999))
    rng = np.random.default_rng(seed)
    if dist == "gaussian":
        sigma = math.sqrt(-2.0 * math.log(kappa) / m_params)
        return anchor + rng.normal(0.0, sigma, size=anchor.shape)
    if dist == "uniform":
        r = math.sqrt(6.0 * (1.0 - kappa ** (1.0 / m_params)))
        return anchor + rng.uniform(-r, r, size=anchor.shape)
    raise ValueError(f"Unsupported distribution: {dist}")


def identity_block_init(
    layers: int,
    num_qubits: int,
    *,
    seed: int | None = None,
    noise_std: float,
) -> np.ndarray:
    """Initialize paired rotation blocks near identity so effective initial depth is O(1)."""
    rng = np.random.default_rng(seed)
    params = np.zeros((layers, num_qubits, 3), dtype=np.float64)
    half = layers // 2
    for layer in range(half):
        block = rng.uniform(-np.pi, np.pi, size=(num_qubits, 3))
        params[layer] = block
        params[layers - 1 - layer, :, 0] = -block[:, 2]
        params[layers - 1 - layer, :, 1] = -block[:, 1]
        params[layers - 1 - layer, :, 2] = -block[:, 0]
    params += rng.normal(0.0, noise_std, size=params.shape)
    return params


def _local_z0_observable(num_qubits: int) -> np.ndarray:
    ops = [Z] + [I2] * (num_qubits - 1)
    return kron_all(ops)


def _commutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def estimate_dla_dimension(
    num_qubits: int,
    *,
    equivariant: bool = False,
    generators: list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
    max_basis: int = 256,
    tol: float = 1e-8,
) -> int:
    """Compute/bound the Dynamical Lie Algebra dimension dim(g) via Lie closure.

    When ``generators`` is supplied, computes the exact Lie closure of those
    arbitrary generator matrices (up to ``max_basis``) for any qubit count
    within memory limits rather than falling back to closed-form defaults.
    """
    if generators is not None:
        gen_list = [np.asarray(g, dtype=np.complex128) for g in generators]
        if not gen_list:
            return 0
        expected_dim = 1 << num_qubits
        if any(g.shape != (expected_dim, expected_dim) for g in gen_list):
            raise ValueError(f"Each generator must have shape ({expected_dim}, {expected_dim}).")
    elif num_qubits > 4:
        if equivariant:
            return int((num_qubits + 3) * (num_qubits + 2) * (num_qubits + 1) // 6 - 1)
        return (1 << (2 * num_qubits)) - 1
    else:
        gen_list = []
        if equivariant:
            hx = sum(
                kron_all([X if q == i else I2 for q in range(num_qubits)])
                for i in range(num_qubits)
            )
            hy = sum(
                kron_all([Y if q == i else I2 for q in range(num_qubits)])
                for i in range(num_qubits)
            )
            hzz = sum(
                kron_all([Z if q in (i, j) else I2 for q in range(num_qubits)])
                for i in range(num_qubits)
                for j in range(i + 1, num_qubits)
            )
            gen_list = [1.0j * hx, 1.0j * hy, 1.0j * hzz]
        else:
            for i in range(num_qubits):
                gen_list.append(1.0j * kron_all([X if q == i else I2 for q in range(num_qubits)]))
                gen_list.append(1.0j * kron_all([Y if q == i else I2 for q in range(num_qubits)]))
            for i in range(num_qubits):
                j = (i + 1) % num_qubits
                gen_list.append(
                    1.0j * kron_all([Z if q in (i, j) else I2 for q in range(num_qubits)])
                )

    basis_mats: list[np.ndarray] = []
    basis_vecs: list[np.ndarray] = []

    def try_add(mat: np.ndarray) -> bool:
        vec = mat.ravel()
        for bv in basis_vecs:
            vec = vec - np.vdot(bv, vec) * bv
        norm = float(np.linalg.norm(vec))
        if norm > tol:
            unit = vec / norm
            basis_vecs.append(unit)
            basis_mats.append(unit.reshape(mat.shape))
            return True
        return False

    for g in gen_list:
        try_add(g)

    idx = 0
    while idx < len(basis_mats) and len(basis_mats) < max_basis:
        curr = basis_mats[idx]
        for g in gen_list:
            if len(basis_mats) >= max_basis:
                break
            try_add(_commutator(curr, g))
        idx += 1

    return len(basis_mats)


def diagnose_barren_plateau(
    num_qubits: int,
    layers: int,
    num_samples: int,
    *,
    small_angle_std: float,
    seed: int | None = None,
    observable: np.ndarray | None = None,
    ansatz=None,
    param_shape: tuple[int, ...] | None = None,
    param_index: tuple[int, ...] = (0, 0, 1),
    generators: list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
    equivariant: bool = False,
    gradient_threshold: float = 1e-4,
) -> BarrenPlateauReport:
    """Empirically compare parameter-shift gradient variance: small-angle vs. uniform random."""
    rng = np.random.default_rng(seed)
    obs = (
        _local_z0_observable(num_qubits)
        if observable is None
        else np.asarray(observable, dtype=np.complex128)
    )
    ansatz_fn = apply_hardware_efficient_to_state if ansatz is None else ansatz
    shape = (layers, num_qubits, 3) if param_shape is None else tuple(param_shape)
    ket0 = zero_state(num_qubits)
    shift = 0.5 * np.pi

    def param_shift_grad(params: np.ndarray) -> float:
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[param_index] += shift
        p_minus[param_index] -= shift
        psi_p = ansatz_fn(ket0, p_plus, num_qubits)
        psi_m = ansatz_fn(ket0, p_minus, num_qubits)
        e_p = float(np.real(np.vdot(psi_p, obs @ psi_p)))
        e_m = float(np.real(np.vdot(psi_m, obs @ psi_m)))
        return 0.5 * (e_p - e_m)

    small_grads: list[float] = []
    rand_grads: list[float] = []
    for _ in range(num_samples):
        p_small = rng.normal(0.0, small_angle_std, size=shape)
        p_rand = rng.uniform(-np.pi, np.pi, size=shape)
        small_grads.append(param_shift_grad(p_small))
        rand_grads.append(param_shift_grad(p_rand))

    var_small = float(np.var(small_grads))
    var_rand = float(np.var(rand_grads))
    ratio = var_small / (var_rand + 1e-12)
    dla_dim = estimate_dla_dimension(num_qubits, equivariant=equivariant, generators=generators)
    status = (
        "healthy_localized_gradient"
        if var_small >= gradient_threshold
        else "warning_vanishing_gradient"
    )
    return BarrenPlateauReport(
        num_qubits=num_qubits,
        num_samples=num_samples,
        small_angle_grad_variance=var_small,
        uniform_random_grad_variance=var_rand,
        variance_gain_ratio=ratio,
        estimated_dla_dimension=dla_dim,
        hilbert_space_dim=1 << num_qubits,
        trainability_status=status,
    )
