"""10-minute quickstart assistant for OpenQML.

Provides classical-friendly configuration recommendation (`suggest_config`),
one-line in-place PyTorch model upgrading (`embed_quantum_layer` / `embed_hybrid_layer`),
zero-quantum-jargon PyTorch builders (`HybridLinear`, `HybridResidualBlock`,
`HybridMLP`, `HybridClassifier`, `HybridRegressor`, `auto_layer`), and
sub-2-second end-to-end baseline comparisons (`quick_benchmark`).

All deep-learning framework imports (`torch`, `jax`, `flax`) are strictly lazy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .errors import MissingDependencyError, ValidationError
from .qml import dropin as _dropin
from .qml.dropin import (
    CapacityLevel,
    HybridClassifier,
    HybridRegressor,
    auto_layer,
)
from .qml.unified_hybrid import UnifiedHybridLayer

BenchmarkTask = Literal["classification", "regression", "portfolio"]

_CAPACITY_SPECS: dict[str, tuple[int, int, float]] = {
    "small": (4, 1, 1.2),
    "medium": (6, 2, 4.5),
    "large": (8, 3, 14.0),
    "expressive": (8, 3, 14.0),
}


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for embed_quantum_layer / HybridLinear / HybridResidualBlock. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_capacity(capacity: str) -> tuple[int, int, float]:
    if capacity not in _CAPACITY_SPECS:
        raise ValidationError(
            f"capacity must be one of ('small', 'medium', 'large', 'expressive'); got {capacity!r}."
        )
    return _CAPACITY_SPECS[capacity]


def _validate_seed(seed: Any, *, allow_none: bool = True) -> int | None:
    if seed is None:
        if allow_none:
            return None
        raise ValidationError("seed must be a non-negative integer; got None.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")
    sval = int(seed)
    if sval < 0:
        raise ValidationError(f"seed must be a non-negative integer; got {sval}.")
    return sval


@dataclass(frozen=True)
class AutoConfig:
    """Classical-friendly recommendation returned by `suggest_config`."""

    in_features: int
    out_features: int
    capacity: CapacityLevel
    latency_budget_ms: float
    estimated_latency_ms: float
    n_qubits: int
    n_layers: int
    latent_dim: int
    residual_recommended: bool
    rationale: str

    @property
    def hidden_dim(self) -> int:
        """Alias for `latent_dim`."""
        return self.latent_dim

    def summary(self) -> str:
        return (
            f"AutoConfig(capacity={self.capacity!r}, "
            f"in={self.in_features} -> out={self.out_features}, "
            f"hidden_dim={self.latent_dim}, "
            f"est_latency={self.estimated_latency_ms:.2f}ms / "
            f"budget={self.latency_budget_ms:.2f}ms, "
            f"residual={self.residual_recommended})"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


def suggest_config(
    in_features: int,
    out_features: int,
    *,
    latency_budget_ms: float = 10.0,
) -> AutoConfig:
    """Recommend hybrid layer capacity from classical dimensions and latency budget."""
    if (
        isinstance(in_features, (bool, np.bool_))
        or not isinstance(in_features, (int, np.integer))
        or int(in_features) < 1
    ):
        raise ValidationError(f"in_features must be a positive integer; got {in_features!r}.")
    if (
        isinstance(out_features, (bool, np.bool_))
        or not isinstance(out_features, (int, np.integer))
        or int(out_features) < 1
    ):
        raise ValidationError(f"out_features must be a positive integer; got {out_features!r}.")
    in_features = int(in_features)
    out_features = int(out_features)
    if isinstance(latency_budget_ms, (bool, np.bool_)) or not isinstance(
        latency_budget_ms, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(
            f"latency_budget_ms must be positive and finite; got {latency_budget_ms!r}."
        )
    budget = float(latency_budget_ms)
    if not math.isfinite(budget) or budget <= 0.0:
        raise ValidationError(
            f"latency_budget_ms must be positive and finite; got {latency_budget_ms!r}."
        )

    proj_overhead_ms = 0.004 * (in_features + out_features)
    chosen_cap: CapacityLevel = "small"
    chosen_est = _CAPACITY_SPECS["small"][2] + proj_overhead_ms

    for cap in ("expressive", "medium", "small"):
        _, _, base_ms = _CAPACITY_SPECS[cap]
        est = base_ms + proj_overhead_ms
        if est <= budget or cap == "small":
            chosen_cap = cap  # type: ignore[assignment]
            chosen_est = est
            break

    n_qubits, n_layers, _ = _CAPACITY_SPECS[chosen_cap]
    if chosen_cap == "small":
        rationale = (
            f"Tight latency budget ({budget:.1f} ms): selected 'small' capacity "
            f"({n_qubits}-dim bottleneck, 1 block) for sub-few-ms inference."
        )
    elif chosen_cap == "medium":
        rationale = (
            f"Balanced latency budget ({budget:.1f} ms): selected 'medium' capacity "
            f"({n_qubits}-dim bottleneck, 2 blocks) with residual skip for stable training."
        )
    else:
        rationale = (
            f"Generous latency budget ({budget:.1f} ms): selected 'expressive' capacity "
            f"({n_qubits}-dim bottleneck, 3 blocks) for richer non-linear feature mixing."
        )

    return AutoConfig(
        in_features=in_features,
        out_features=out_features,
        capacity=chosen_cap,
        latency_budget_ms=budget,
        estimated_latency_ms=round(chosen_est, 3),
        n_qubits=n_qubits,
        n_layers=n_layers,
        latent_dim=n_qubits,
        residual_recommended=True,
        rationale=rationale,
    )


def _make_torch_dropin_module(
    in_features: int,
    out_features: int,
    *,
    hidden_dim: int | None = None,
    capacity: CapacityLevel = "medium",
    residual: bool = True,
    residual_scale: float = 0.2,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    shortcut_weight: Any = None,
    shortcut_bias: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """Create a picklable `torch.nn.Module` by delegating directly to `openqml.qml.dropin`."""
    torch = _import_torch()
    _validate_capacity(capacity)
    seed = _validate_seed(seed, allow_none=True)
    target_dtype = torch.float32 if dtype is None else dtype

    if residual and shortcut_weight is None:
        mod = _dropin.QuantumResidualBlock(
            in_features,
            out_features,
            hidden_dim=hidden_dim,
            capacity=capacity,
            residual_scale=residual_scale,
            bias=bias,
            seed=seed,
            device=device,
            dtype=target_dtype,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        return mod.to_torch(dtype=target_dtype, device=device)

    mod_lin = _dropin.QuantumLinear(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        capacity=capacity,
        residual=residual,
        bias=bias,
        seed=seed,
        device=device,
        dtype=target_dtype,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )
    return mod_lin.to_torch(
        dtype=target_dtype,
        device=device,
        shortcut_weight=shortcut_weight,
        shortcut_bias=shortcut_bias,
    )


def QuantumLinear(
    in_features: int,
    out_features: int,
    *,
    hidden_dim: int | None = None,
    capacity: CapacityLevel = "medium",
    residual: bool = False,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """PyTorch linear module delegating to `openqml.qml.dropin.QuantumLinear`."""
    return _make_torch_dropin_module(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        capacity=capacity,
        residual=residual,
        bias=bias,
        seed=seed,
        dtype=dtype,
        device=device,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )


def QuantumResidualBlock(
    in_features: int,
    out_features: int | None = None,
    *,
    hidden_dim: int | None = None,
    capacity: CapacityLevel = "medium",
    residual_scale: float = 0.2,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """PyTorch residual block delegating to `openqml.qml.dropin.QuantumResidualBlock`."""
    out_dim = in_features if out_features is None else out_features
    return _make_torch_dropin_module(
        in_features,
        out_dim,
        hidden_dim=hidden_dim,
        capacity=capacity,
        residual=True,
        residual_scale=residual_scale,
        bias=bias,
        seed=seed,
        dtype=dtype,
        device=device,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )


def HybridMLP(
    in_features: int,
    hidden_dim: int,
    out_features: int,
    *,
    num_layers: int = 2,
    capacity: CapacityLevel = "small",
    residual: bool = True,
    bias: bool = True,
    dropout: float = 0.0,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
) -> Any:
    """PyTorch MLP builder delegating to `openqml.qml.dropin.HybridMLP`."""
    torch = _import_torch()
    target_dtype = torch.float32 if dtype is None else dtype
    mlp = _dropin.HybridMLP(
        in_features,
        hidden_dim,
        out_features,
        num_layers=num_layers,
        capacity=capacity,
        residual=residual,
        bias=bias,
        dropout=dropout,
        seed=seed,
        device=device,
        dtype=target_dtype,
    )
    return mlp.to_torch(dtype=target_dtype, device=device)


# Zero-quantum-jargon aliases
HybridLinear = QuantumLinear
HybridResidualBlock = QuantumResidualBlock


def embed_quantum_layer(
    model: Any,
    target_layer: str | Any | None = None,
    *,
    hidden_dim: int | None = None,
    capacity: CapacityLevel = "medium",
    residual: bool = True,
    seed: int | None = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """Upgrade a PyTorch `nn.Module` in-place by replacing an `nn.Linear` layer.

    If `target_layer` is `None`, automatically selects the second-to-last
    `nn.Linear` layer (or the only `nn.Linear` if there is just one), keeping
    input and output dimensions identical.
    """
    torch = _import_torch()
    _validate_capacity(capacity)
    seed = _validate_seed(seed, allow_none=True)
    if not isinstance(model, torch.nn.Module):
        raise ValidationError(f"Expected a torch.nn.Module; got {type(model).__name__}.")

    if isinstance(model, torch.nn.Linear) and (target_layer is None or target_layer is model):
        replacement = _make_torch_dropin_module(
            model.in_features,
            model.out_features,
            hidden_dim=hidden_dim,
            capacity=capacity,
            residual=residual,
            bias=(model.bias is not None),
            seed=seed,
            dtype=model.weight.dtype,
            device=model.weight.device,
            shortcut_weight=model.weight.data if residual else None,
            shortcut_bias=model.bias.data if (residual and model.bias is not None) else None,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        replacement.train(model.training)
        return replacement

    def _is_hybrid_wrapper(mod: Any) -> bool:
        return (
            hasattr(mod, "q_layer")
            or hasattr(mod, "q_linear")
            or hasattr(mod, "quantum")
            or hasattr(mod, "hybrid_layer")
            or (hasattr(mod, "readout") and hasattr(mod, "encoder"))
        )

    linear_entries: list[tuple[Any, str, str, Any]] = []
    visited: set[int] = set()

    def _collect_linears(parent_mod: Any, prefix: str) -> None:
        mod_id = id(parent_mod)
        if mod_id in visited:
            return
        visited.add(mod_id)
        for child_name, child_mod in parent_mod.named_children():
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child_mod, torch.nn.Linear):
                linear_entries.append((parent_mod, child_name, full_name, child_mod))
            elif not _is_hybrid_wrapper(child_mod):
                _collect_linears(child_mod, full_name)

    if not _is_hybrid_wrapper(model):
        _collect_linears(model, "")

    if not linear_entries:
        raise ValidationError("No torch.nn.Linear layer found in model to replace.")

    chosen: tuple[Any, str, str, Any] | None = None
    if target_layer is None:
        chosen = linear_entries[-2] if len(linear_entries) >= 2 else linear_entries[0]
    elif isinstance(target_layer, int) and not isinstance(target_layer, bool):
        if not isinstance(model, (torch.nn.Sequential, torch.nn.ModuleList)):
            raise ValidationError(
                "Integer index target_layer is only supported for nn.Sequential or nn.ModuleList."
            )
        seq_len = len(model)
        idx = target_layer if target_layer >= 0 else seq_len + target_layer
        if idx < 0 or idx >= seq_len:
            raise ValidationError(
                f"target_layer index {target_layer} out of range for container of length {seq_len}."
            )
        target_mod = model[idx]
        if not isinstance(target_mod, torch.nn.Linear):
            raise ValidationError(
                f"Layer at index {target_layer} is {type(target_mod).__name__}, not nn.Linear."
            )
        chosen = (model, str(idx), str(idx), target_mod)
    elif isinstance(target_layer, str):
        exact_matches = [entry for entry in linear_entries if entry[2] == target_layer]
        if exact_matches:
            chosen = exact_matches[0]
        else:
            short_matches = [entry for entry in linear_entries if entry[1] == target_layer]
            if len(short_matches) == 1:
                chosen = short_matches[0]
            elif len(short_matches) > 1:
                matched = [e[2] for e in short_matches]
                raise ValidationError(
                    f"Ambiguous target_layer {target_layer!r}; matches {matched}. "
                    "Specify the full dotted layer path."
                )
        if chosen is None:
            available = [e[2] for e in linear_entries]
            raise ValidationError(
                f"target_layer {target_layer!r} not found among nn.Linear layers: {available}."
            )
    elif isinstance(target_layer, torch.nn.Module):
        for entry in linear_entries:
            if entry[3] is target_layer:
                chosen = entry
                break
        if chosen is None:
            raise ValidationError("Provided target_layer module is not a nn.Linear inside model.")
    else:
        raise ValidationError(
            f"target_layer must be None, a layer name/index, or an nn.Linear module; "
            f"got {type(target_layer).__name__}."
        )

    parent_mod, attr_name, _, orig_linear = chosen
    replacement = _make_torch_dropin_module(
        orig_linear.in_features,
        orig_linear.out_features,
        hidden_dim=hidden_dim,
        capacity=capacity,
        residual=residual,
        bias=(orig_linear.bias is not None),
        seed=seed,
        dtype=orig_linear.weight.dtype,
        device=orig_linear.weight.device,
        shortcut_weight=orig_linear.weight.data if residual else None,
        shortcut_bias=orig_linear.bias.data
        if (residual and orig_linear.bias is not None)
        else None,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )
    replacement.train(orig_linear.training)
    if isinstance(parent_mod, torch.nn.ModuleDict):
        parent_mod[attr_name] = replacement
    else:
        setattr(parent_mod, attr_name, replacement)
    return model


embed_hybrid_layer = embed_quantum_layer


@dataclass(frozen=True)
class QuickstartReport:
    """End-to-end comparison report returned by `quick_benchmark`."""

    task: BenchmarkTask
    classical_metric_name: str
    classical_metric: float
    quantum_metric_name: str
    quantum_metric: float
    classical_time_ms: float
    quantum_time_ms: float
    seed: int
    summary: str

    def __str__(self) -> str:
        return self.summary

    def __repr__(self) -> str:
        return (
            f"QuickstartReport(task={self.task!r}, "
            f"classical_{self.classical_metric_name}={self.classical_metric:.3f}, "
            f"hybrid_{self.quantum_metric_name}={self.quantum_metric:.3f}, "
            f"seed={self.seed})"
        )


def _ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    l2: float = 1e-2,
) -> np.ndarray:
    x_tr = np.hstack([x_train, np.ones((x_train.shape[0], 1), dtype=np.float64)])
    x_te = np.hstack([x_test, np.ones((x_test.shape[0], 1), dtype=np.float64)])
    reg = l2 * np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_train)
    return x_te @ w


def quick_benchmark(
    task: BenchmarkTask = "classification",
    *,
    seed: int = 42,
) -> QuickstartReport:
    """Run a sub-2-second synthetic diagnostic measuring classical baseline and OpenQML hybrid
    metrics.
    """
    if task not in ("classification", "regression", "portfolio"):
        raise ValidationError(
            f"task must be 'classification', 'regression', or 'portfolio'; got {task!r}."
        )
    seed_val = _validate_seed(seed, allow_none=False)
    assert seed_val is not None
    seed = seed_val
    rng = np.random.default_rng(seed)

    if task == "classification":
        # Concentric ring binary classification (non-linearly separable)
        n_samples = 120
        angles = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
        y = (np.arange(n_samples) >= n_samples // 2).astype(np.float64)
        radii = np.where(y == 1.0, 1.35, 0.45) + rng.normal(0.0, 0.12, size=n_samples)
        x = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        perm = rng.permutation(n_samples)
        x, y = x[perm], y[perm]
        x_tr, x_te = x[:80], x[80:]
        y_tr, y_te = y[:80], y[80:]

        t0 = time.perf_counter()
        pred_cls = (_ridge_fit_predict(x_tr, y_tr * 2.0 - 1.0, x_te) >= 0.0).astype(np.float64)
        c_ms = (time.perf_counter() - t0) * 1000.0
        c_acc = float(np.mean(pred_cls == y_te))

        t1 = time.perf_counter()
        q_layer = UnifiedHybridLayer.from_dims(4, 1, seed=seed)
        x_tr_q = np.hstack([x_tr, x_tr])
        x_te_q = np.hstack([x_te, x_te])
        z_tr = q_layer.forward(x_tr_q)
        z_te = q_layer.forward(x_te_q)
        pred_q = (_ridge_fit_predict(z_tr, y_tr * 2.0 - 1.0, z_te) >= 0.0).astype(np.float64)
        q_ms = (time.perf_counter() - t1) * 1000.0
        q_acc = float(np.mean(pred_q == y_te))

        summary = (
            f"[OpenQML Quickstart Benchmark: classification (seed={seed})]\n"
            f"  Classical Linear Baseline : accuracy={c_acc:.3f} ({c_ms:.1f} ms)\n"
            f"  OpenQML Hybrid Model      : accuracy={q_acc:.3f} ({q_ms:.1f} ms)"
        )
        return QuickstartReport(
            task="classification",
            classical_metric_name="accuracy",
            classical_metric=c_acc,
            quantum_metric_name="accuracy",
            quantum_metric=q_acc,
            classical_time_ms=c_ms,
            quantum_time_ms=q_ms,
            seed=seed,
            summary=summary,
        )

    if task == "regression":
        n_samples = 100
        x = rng.uniform(-1.5, 1.5, size=(n_samples, 2))
        y = np.sin(2.0 * x[:, 0]) * np.cos(2.0 * x[:, 1]) + rng.normal(0.0, 0.05, size=n_samples)
        x_tr, x_te = x[:70], x[70:]
        y_tr, y_te = y[:70], y[70:]

        def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            return 1.0 - ss_res / max(ss_tot, 1e-12)

        t0 = time.perf_counter()
        pred_c = _ridge_fit_predict(x_tr, y_tr, x_te)
        c_ms = (time.perf_counter() - t0) * 1000.0
        c_r2 = _r2(y_te, pred_c)

        t1 = time.perf_counter()
        q_layer = UnifiedHybridLayer.from_dims(4, 1, seed=seed)
        x_tr_q = np.hstack([x_tr, x_tr])
        x_te_q = np.hstack([x_te, x_te])
        z_tr = q_layer.forward(x_tr_q)
        z_te = q_layer.forward(x_te_q)
        pred_q = _ridge_fit_predict(z_tr, y_tr, z_te, l2=1e-3)
        q_ms = (time.perf_counter() - t1) * 1000.0
        q_r2 = _r2(y_te, pred_q)

        summary = (
            f"[OpenQML Quickstart Benchmark: regression (seed={seed})]\n"
            f"  Classical Linear Baseline : r2={c_r2:.3f} ({c_ms:.1f} ms)\n"
            f"  OpenQML Hybrid Model      : r2={q_r2:.3f} ({q_ms:.1f} ms)"
        )
        return QuickstartReport(
            task="regression",
            classical_metric_name="r2",
            classical_metric=c_r2,
            quantum_metric_name="r2",
            quantum_metric=q_r2,
            classical_time_ms=c_ms,
            quantum_time_ms=q_ms,
            seed=seed,
            summary=summary,
        )

    # task == "portfolio"
    from .finance.quantum import CardinalityProblem
    from .finance.quantum_portfolio import WarmStartCVaRQAOAPlan

    n_assets = 4
    n_days = 120
    means = np.array([0.0002, 0.0012, 0.0015, -0.0001], dtype=np.float64)
    vols = np.array([0.014, 0.011, 0.012, 0.016], dtype=np.float64)
    rets = rng.normal(means, vols, size=(n_days, n_assets))
    mu = np.mean(rets, axis=0)
    cov = np.cov(rets, rowvar=False)

    def _sharpe(w: np.ndarray) -> float:
        port_rets = rets @ w
        std = float(np.std(port_rets))
        return float(np.mean(port_rets) / max(std, 1e-12) * math.sqrt(252.0))

    t0 = time.perf_counter()
    w_equal = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    c_ms = (time.perf_counter() - t0) * 1000.0
    c_sharpe = _sharpe(w_equal)

    t1 = time.perf_counter()
    prob = CardinalityProblem(matrix=0.5 * cov, linear=-mu, cardinality=2)
    plan = WarmStartCVaRQAOAPlan(prob, depth=1)
    res = plan.solve(max_evals=16)
    bits = np.asarray(res.best_bitstring, dtype=np.float64)
    w_q = bits / max(float(np.sum(bits)), 1.0)
    q_ms = (time.perf_counter() - t1) * 1000.0
    q_sharpe = _sharpe(w_q)

    summary = (
        f"[OpenQML Quickstart Benchmark: portfolio (seed={seed})]\n"
        f"  Classical Equal-Weight    : sharpe_ratio={c_sharpe:.3f} ({c_ms:.1f} ms)\n"
        f"  OpenQML Hybrid Optimizer  : sharpe_ratio={q_sharpe:.3f} ({q_ms:.1f} ms)"
    )
    return QuickstartReport(
        task="portfolio",
        classical_metric_name="sharpe_ratio",
        classical_metric=c_sharpe,
        quantum_metric_name="sharpe_ratio",
        quantum_metric=q_sharpe,
        classical_time_ms=c_ms,
        quantum_time_ms=q_ms,
        seed=seed,
        summary=summary,
    )


__all__ = [
    "AutoConfig",
    "QuickstartReport",
    "QuantumLinear",
    "QuantumResidualBlock",
    "HybridLinear",
    "HybridResidualBlock",
    "HybridMLP",
    "HybridClassifier",
    "HybridRegressor",
    "auto_layer",
    "embed_quantum_layer",
    "embed_hybrid_layer",
    "quick_benchmark",
    "suggest_config",
]
