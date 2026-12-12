"""Quantum Neural Tangent Kernel (QNTK), QNG-NTK, Effective Dimension, and Lazy-vs-Rich
diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import real
from ._common import _numpy_value
from .adjoint import adjoint_vjp
from .geometry import quantum_metric


@dataclass(frozen=True)
class QNTKResult:
    """Empirical Euclidean QNTK and optional Natural Tangent Kernel (QNG-NTK)."""

    jacobian: np.ndarray
    ntk: np.ndarray
    natural_ntk: np.ndarray | None
    eigenvalues: np.ndarray
    condition_number: float


@dataclass(frozen=True)
class EffectiveDimensionResult:
    """Effective dimension estimate (local participation ratio or global Fisher log-det)."""

    value: float
    normalized: float
    mode: str
    num_parameters: int


@dataclass(frozen=True)
class LazyRichSnapshot:
    """Single training-step snapshot of QNTK drift and regime classification."""

    step: int
    relative_drift: float
    cka_to_init: float
    condition_number: float
    regime: Literal["lazy", "transitional", "rich"]


def _centered_cka(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> float:
    ma = float(np.max(np.abs(A))) if A.size else 0.0
    mb = float(np.max(np.abs(B))) if B.size else 0.0
    if ma == 0.0 or mb == 0.0:
        return 0.0
    A_s = A / ma
    B_s = B / mb
    Ac = A_s - A_s.mean(axis=0, keepdims=True) - A_s.mean(axis=1, keepdims=True) + A_s.mean()
    Bc = B_s - B_s.mean(axis=0, keepdims=True) - B_s.mean(axis=1, keepdims=True) + B_s.mean()
    sa = float(np.max(np.abs(Ac))) if Ac.size else 0.0
    sb = float(np.max(np.abs(Bc))) if Bc.size else 0.0
    if sa <= eps or sb <= eps:
        return 0.0
    Ac_s = Ac / sa
    Bc_s = Bc / sb
    num = float(np.sum(Ac_s * Bc_s))
    den = float(np.sqrt(np.sum(Ac_s * Ac_s) * np.sum(Bc_s * Bc_s)))
    if den <= eps:
        return 0.0
    return float(np.clip(num / den, -1.0, 1.0))


def empirical_qntk(
    circuit: Circuit,
    observable: PauliString | Hamiltonian,
    X: np.ndarray,
    feature_params: Sequence[str],
    weight_params: Sequence[str],
    weights: Sequence[float],
    *,
    include_natural: bool = False,
    damping: float = 1e-4,
    fisher_matrix: np.ndarray | None = None,
) -> QNTKResult:
    """Compute the empirical QNTK Theta = J J^T and optional QNG-NTK J (F + lambda I)^{-1} J^T.

    Uses OpenQML's exact adjoint_vjp to form the (N, P) Jacobian J in O(N) backward
    passes, and optionally solves (F + damping * I) Z^T = J^T using OpenQML's
    quantum_fisher matrix without explicit matrix inversion.
    """
    X_raw = _numpy_value(X)
    if X_raw.ndim != 2 or X_raw.shape[1] != len(feature_params) or X_raw.dtype.kind not in "iuf":
        raise ValidationError(
            "X must have shape (N, len(feature_params)) with finite real entries."
        )
    X_arr = X_raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(X_arr)):
        raise ValidationError("X must contain only finite real entries.")
    w_raw = _numpy_value(weights)
    if w_raw.dtype.kind not in "iuf":
        raise ValidationError("weights must contain only finite real entries.")
    w = w_raw.astype(np.float64, copy=False).reshape(-1)
    if w.shape[0] != len(weight_params) or not np.all(np.isfinite(w)):
        raise ValidationError("weights length must match weight_params with finite real entries.")
    damping = real(damping)
    if damping <= 0.0:
        raise ValidationError("damping must be strictly positive.")

    n_samples = X_arr.shape[0]
    n_weights = len(weight_params)
    J = np.zeros((n_samples, n_weights), dtype=np.float64)
    w_names = tuple(p.name if hasattr(p, "name") else str(p) for p in weight_params)
    f_names = tuple(p.name if hasattr(p, "name") else str(p) for p in feature_params)
    if len(set(f_names)) != len(f_names):
        raise ValidationError("feature_params must not contain duplicate parameter names.")
    if len(set(w_names)) != len(w_names):
        raise ValidationError("weight_params must not contain duplicate parameter names.")
    overlap = set(f_names) & set(w_names)
    if overlap:
        raise ValidationError(
            f"feature_params and weight_params must be disjoint; overlap: {sorted(overlap)}."
        )

    for i in range(n_samples):
        mapping = {name: float(val) for name, val in zip(f_names, X_arr[i], strict=False)}
        mapping.update({name: float(val) for name, val in zip(w_names, w, strict=False)})
        grads = np.asarray(
            adjoint_vjp(
                circuit,
                (observable,),
                mapping,
                np.ones((1, 1), dtype=np.float64),
                parameters=w_names,
            ),
            dtype=np.float64,
        ).reshape(-1)
        J[i, :] = grads

    ntk = J @ J.T
    ntk = 0.5 * (ntk + ntk.T)
    evals = np.linalg.eigvalsh(ntk)
    max_e = float(np.max(evals)) if evals.size else 0.0
    pos = evals[evals > 1e-12]
    cond = float(max_e / float(np.min(pos))) if pos.size else float("inf")

    nat_ntk: np.ndarray | None = None
    if include_natural:
        if fisher_matrix is not None:
            F_raw = _numpy_value(fisher_matrix)
            if F_raw.shape != (n_weights, n_weights) or F_raw.dtype.kind not in "iuf":
                raise ValidationError(
                    f"fisher_matrix must have shape ({n_weights}, {n_weights}) with "
                    f"finite real entries."
                )
            F = F_raw.astype(np.float64, copy=False)
            if not np.all(np.isfinite(F)):
                raise ValidationError("fisher_matrix must contain only finite real entries.")
        else:
            # Average QFIM over the dataset X using OpenQML's quantum_fisher
            F = np.zeros((n_weights, n_weights), dtype=np.float64)
            for i in range(n_samples):
                mapping = {name: float(val) for name, val in zip(f_names, X_arr[i], strict=False)}
                mapping.update({name: float(val) for name, val in zip(w_names, w, strict=False)})
                fi = np.asarray(
                    4.0
                    * np.asarray(
                        quantum_metric(circuit, parameters=w_names).matrix(mapping),
                        dtype=np.float64,
                    ),
                    dtype=np.float64,
                )
                F += fi
            F /= max(1, n_samples)
        F = 0.5 * (F + F.T)
        # Solve (F + damping * I) Z^T = J^T stably with lstsq fallback for singular inputs
        reg = F + damping * np.eye(n_weights, dtype=np.float64)
        try:
            Z_T = np.linalg.solve(reg, J.T)
        except np.linalg.LinAlgError:
            Z_T = np.linalg.lstsq(reg, J.T, rcond=None)[0]
        nat_ntk = J @ Z_T
        nat_ntk = 0.5 * (nat_ntk + nat_ntk.T)

    return QNTKResult(
        jacobian=J,
        ntk=ntk,
        natural_ntk=nat_ntk,
        eigenvalues=evals,
        condition_number=cond,
    )


def effective_dimension(
    fisher_samples: np.ndarray | Sequence[np.ndarray],
    *,
    mode: Literal["participation_ratio", "diag_pr", "global_logdet"] = "participation_ratio",
    n_samples: int | None = None,
    gamma: float = 1.0,
) -> EffectiveDimensionResult:
    """Compute local QFIM participation ratio or global Fisher effective dimension.

    - ``"participation_ratio"``: d_PR(F) = (Tr F)^2 / Tr(F^2) in [1, rank(F)].
    - ``"diag_pr"``: d_PR,diag(F) = (sum F_ii)^2 / sum F_ii^2 in [1, P].
    - ``"global_logdet"``: Abbas et al. / Fisher log-det effective dimension over
      parameter samples {F(theta_k)}, computed via float64 eigh + log1p to prevent
      determinant overflow/underflow.
    """
    raw_arr = _numpy_value(fisher_samples)
    if raw_arr.dtype.kind not in "iuf":
        raise ValidationError("fisher_samples must contain finite real numeric entries.")
    arr = raw_arr.astype(np.float64, copy=False)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValidationError("fisher_samples must have shape (P, P) or (M, P, P).")
    m, p, _ = arr.shape
    if m < 1:
        raise ValidationError("fisher_samples must contain at least one Fisher matrix.")
    if p < 1:
        raise ValidationError("Fisher matrix dimension P must be at least 1.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("fisher_samples must contain only finite real entries.")

    if mode == "participation_ratio":
        vals = []
        for k in range(m):
            scale = float(np.max(np.abs(arr[k])))
            if scale == 0.0:
                vals.append(0.0)
                continue
            F_s = arr[k] / scale
            F = 0.5 * (F_s + F_s.T)
            eigs = np.maximum(np.linalg.eigvalsh(F), 0.0)
            max_eig = float(np.max(eigs))
            if max_eig <= 0.0:
                vals.append(0.0)
            else:
                scaled = eigs / max_eig
                tr = float(np.sum(scaled))
                tr2 = float(np.sum(scaled * scaled))
                vals.append(tr * tr / tr2)
        val = float(np.mean(vals))
        return EffectiveDimensionResult(value=val, normalized=val / p, mode=mode, num_parameters=p)

    if mode == "diag_pr":
        vals = []
        for k in range(m):
            diag = np.maximum(np.diag(arr[k]), 0.0)
            max_d = float(np.max(diag))
            if max_d <= 0.0:
                vals.append(0.0)
            else:
                scaled = diag / max_d
                s1 = float(np.sum(scaled))
                s2 = float(np.sum(scaled * scaled))
                vals.append(s1 * s1 / s2)
        val = float(np.mean(vals))
        return EffectiveDimensionResult(value=val, normalized=val / p, mode=mode, num_parameters=p)

    if mode == "global_logdet":
        if n_samples is None:
            raise ValidationError("global_logdet mode requires n_samples >= 3.")
        n_samples = integer(n_samples, "n_samples", 3)
        gamma = real(gamma)
        if gamma <= 0.0:
            raise ValidationError("gamma must be strictly positive.")
        log_n = math.log(n_samples)
        log_alpha = math.log(gamma) + log_n - math.log(2.0 * math.pi * log_n)
        if log_alpha <= 0.0:
            raise ValidationError("gamma * n_samples / (2 * pi * log(n_samples)) must exceed 1.")
        pos_eigs_per_sample: list[tuple[float, np.ndarray]] = []
        max_pos_scale = 0.0
        for k in range(m):
            s_k = float(np.max(np.abs(arr[k])))
            if s_k == 0.0:
                pos_eigs_per_sample.append((0.0, np.zeros(p, dtype=np.float64)))
                continue
            F_s = arr[k] / s_k
            F_s = 0.5 * (F_s + F_s.T)
            e_k = np.maximum(np.linalg.eigvalsh(F_s), 0.0)
            pos_max_k = float(np.max(e_k))
            if pos_max_k > 0.0:
                eff_scale_k = s_k * pos_max_k
                pos_eigs_per_sample.append((eff_scale_k, e_k / pos_max_k))
                if eff_scale_k > max_pos_scale:
                    max_pos_scale = eff_scale_k
            else:
                pos_eigs_per_sample.append((0.0, np.zeros(p, dtype=np.float64)))
        if max_pos_scale == 0.0:
            return EffectiveDimensionResult(value=0.0, normalized=0.0, mode=mode, num_parameters=p)
        scaled_eigs = [
            (eff_s / max_pos_scale) * e_norm if eff_s > 0.0 else e_norm
            for eff_s, e_norm in pos_eigs_per_sample
        ]
        mean_trace = float(np.mean([float(np.sum(e)) for e in scaled_eigs]))
        if mean_trace <= 1e-300:
            return EffectiveDimensionResult(value=0.0, normalized=0.0, mode=mode, num_parameters=p)
        half_log_dets = np.empty(m, dtype=np.float64)
        for k in range(m):
            eigs = (p / mean_trace) * scaled_eigs[k]
            pos_mask = eigs > 0.0
            log_terms = np.zeros_like(eigs)
            if np.any(pos_mask):
                log_prod = log_alpha + np.log(eigs[pos_mask])
                log_terms[pos_mask] = np.where(
                    log_prod > 37.0,
                    log_prod,
                    np.log1p(np.exp(np.minimum(log_prod, 37.0))),
                )
            half_log_dets[k] = 0.5 * float(np.sum(log_terms))
        # log( (1/m) sum_k exp(half_log_dets[k]) ) via log-sum-exp
        shift = float(np.max(half_log_dets))
        log_avg = shift + float(np.log(np.mean(np.exp(half_log_dets - shift))))
        val = float(2.0 * log_avg / log_alpha)
        return EffectiveDimensionResult(value=val, normalized=val / p, mode=mode, num_parameters=p)

    raise ValidationError(
        f"Unsupported mode {mode!r}. Expected 'participation_ratio', 'diag_pr', or 'global_logdet'."
    )


class LazyRichTracker:
    """Track QNTK evolution across training to classify Lazy vs. Rich feature-learning regimes."""

    def __init__(self, *, lazy_threshold: float = 0.1, rich_threshold: float = 0.35) -> None:
        lazy_t = real(lazy_threshold)
        rich_t = real(rich_threshold)
        if lazy_t < 0.0 or rich_t <= lazy_t:
            raise ValidationError(
                "lazy_threshold and rich_threshold must be finite with 0 <= "
                "lazy_threshold < rich_threshold."
            )
        self.lazy_threshold = lazy_t
        self.rich_threshold = rich_t
        self._init_ntk: np.ndarray | None = None
        self.snapshots: list[LazyRichSnapshot] = []

    def record(self, step: int, ntk: np.ndarray) -> LazyRichSnapshot:
        step_val = integer(step, "step", 0)
        K_raw = _numpy_value(ntk)
        if (
            K_raw.dtype.kind not in "iuf"
            or K_raw.ndim != 2
            or K_raw.shape[0] == 0
            or K_raw.shape[0] != K_raw.shape[1]
        ):
            raise ValidationError("ntk must be a non-empty square 2D real numeric matrix.")
        K = K_raw.astype(np.float64, copy=False)
        if not np.all(np.isfinite(K)):
            raise ValidationError("ntk must contain only finite real entries.")
        K = 0.5 * K + 0.5 * K.T
        if self._init_ntk is None:
            self._init_ntk = K.copy()
        elif K.shape != self._init_ntk.shape:
            raise ValidationError(
                f"ntk shape {K.shape} does not match initial shape {self._init_ntk.shape}."
            )
        scale = max(float(np.max(np.abs(K))), float(np.max(np.abs(self._init_ntk))))
        init_scale = float(np.max(np.abs(self._init_ntk)))
        if scale == 0.0:
            drift = 0.0
        else:
            diff_rel = float(np.linalg.norm(K / scale - self._init_ntk / scale, ord="fro"))
            if init_scale > 0.0:
                init_rel = float(np.linalg.norm(self._init_ntk / init_scale, ord="fro"))
                with np.errstate(over="ignore"):
                    drift = float((diff_rel / init_rel) * (scale / init_scale))
            else:
                with np.errstate(over="ignore"):
                    drift = float((scale / 1e-12) * diff_rel) if diff_rel > 0.0 else 0.0
        cka = _centered_cka(self._init_ntk, K)
        k_scale = float(np.max(np.abs(K)))
        if k_scale == 0.0:
            cond = float("inf")
        else:
            evals = np.linalg.eigvalsh(K / k_scale)
            max_e = float(np.max(evals))
            pos = evals[evals > 1e-12 * max(1.0, max_e)]
            cond = float(max_e / float(np.min(pos))) if pos.size and max_e > 0.0 else float("inf")
        if drift < self.lazy_threshold:
            regime: Literal["lazy", "transitional", "rich"] = "lazy"
        elif drift >= self.rich_threshold:
            regime = "rich"
        else:
            regime = "transitional"
        snap = LazyRichSnapshot(
            step=step_val,
            relative_drift=drift,
            cka_to_init=cka,
            condition_number=cond,
            regime=regime,
        )
        self.snapshots.append(snap)
        return snap


__all__ = [
    "EffectiveDimensionResult",
    "LazyRichSnapshot",
    "LazyRichTracker",
    "QNTKResult",
    "effective_dimension",
    "empirical_qntk",
]
