# Native quantum geometry

OpenQML computes exact simulator quantum geometry directly on PyTorch and JAX tensors without building a dense parameter-by-parameter metric matrix.

- Use `oq.quantum_metric` (`QuantumMetricPlan`) for pure unitary circuits under the Fubini-Study metric.
- Use `oq.quantum_fisher` (`QuantumFisherPlan`) for noisy or dynamic circuits under regularized SLD Fisher geometry.

All tensors stay on device inside the framework differentiation graph. For explicit SLD-QFIM studies in HQ-QID, see [Quantum AI](quantum-ai.md#hq-qid-closed-loop-studies).

## Quickstart: spectral natural-gradient step

```python
import torch
import openqml as oq

a, b = oq.Parameter("a"), oq.Parameter("b")
circuit = oq.Circuit(2).ry(a, 0).cx(0, 1).rz(b, 1)
metric = oq.quantum_metric(circuit, parameters=("a", "b"))

theta = torch.tensor([0.3, 0.4], dtype=torch.float64, requires_grad=True)
bindings = dict(zip(metric.parameters, theta, strict=True))
loss = oq.expectations(circuit, [oq.PauliString("ZI")], bindings, backend="torch").sum()
gradient = torch.autograd.grad(loss, theta)[0]

proposal = metric.spectral_step(
    bindings,
    gradient,
    block_shapes=((1, 2),),
    backend="torch",
    damping=0.01,
    mixing=0.1,
    learning_rate=0.01,
    max_step_norm=0.05,
)
with torch.no_grad():
    theta.sub_(proposal.step)
```

## Core operations

Bind parameters in the exact order declared by the plan. Scalar bindings and batched sample axes (with optional sample weights) are both supported.

| Method | Behavior |
| --- | --- |
| `native_matvec(bindings, vector, backend="torch")` | Applies the metric to `vector` matrix-free |
| `native_natural_gradient(bindings, gradient, backend="torch", damping=1e-2)` | Solves the damped linear system and returns a residual certificate |
| `spectral_step(bindings, gradient, block_shapes=((1, 2),), backend="torch")` | Applies active polar mixing to the natural direction under a norm cap |
| `DistanceAwareQNM(plan, block_shapes).step(bindings, gradient, state=state, backend="torch")` | Runs stateful quantum Fisher momentum with a trajectory trust radius |

## Pure-state Fubini-Study metric

`QuantumMetricPlan` computes the real Fubini-Study metric `G` (where quantum Fisher information is `F = 4 * G`). Forward JVP followed by reverse VJP evaluates `G * v` directly on device while projecting out global-phase gauge directions.

- Independent circuit factors add cleanly even with reused or nonlinear parameter expressions.
- Pure-state storage scales exponentially with the largest connected circuit factor.
- This path computes exact simulator geometry rather than finite-shot QPU hardware estimates.

### Nyström preconditioning

Pass `preconditioner_rank=r` to precondition natural-gradient CG solves and `DistanceAwareQNM`. For `p` parameters, `r` deterministic orthonormal cosine probes build a low-rank approximation using `O(p * r + r^2)` extra memory (`r=0` runs plain CG). Reported product counts include the `r` setup products and the final full-system residual check.

Reference: [Frangella, Tropp and Udell, SIAM Journal on Matrix Analysis and Applications](https://doi.org/10.1137/21M1466244).

## Density-state Fisher geometry

`oq.quantum_fisher(circuit, parameters=None, state_damping=1e-4)` builds a `QuantumFisherPlan` for mixed-state circuits containing noise channels or mid-circuit measurements. It exposes the exact same solver interface as `QuantumMetricPlan`. `LayerSpec.fisher_plan(state_damping=1e-4)` binds directly to a layer's weight coordinates.

For each independent connected factor, the plan solves the regularized Sylvester equation:

```text
(rho * L + L * rho) / 2 + state_damping * L = d_rho
```

Key properties:

- **Degeneracy-safe derivatives**: an implicit linear-equation derivative avoids differentiating eigenvectors at repeated eigenvalues (including maximally mixed states).
- **Separate damping controls**: `state_damping` regularizes the density equation while `damping` regularizes the outer parameter-space natural-gradient solve.
- **Marginal quantum state**: final density states marginalize classical measurement records so the metric reflects the post-measurement quantum marginal.
- **Resource scaling**: density storage scales as `4**q` in the largest connected factor and Sylvester solves scale cubically in state dimension. Call `plan.to_dict()` to inspect factor workspace.
- **Compiler support**: full-graph PyTorch JVP compilation requires PyTorch 2.4 or later (PyTorch 2.2 runs eager native transforms).

`DistanceAwareQNM` accepts either plan type and stores `state_damping` in its checkpoint signature to block mismatched restores.

## Streamed empirical geometry

Pass `sample_chunk_size=32` on large sample batches to bound primal and JVP/VJP workspace by chunk size. This option is supported across all geometry plan methods as well as `DistanceAwareQNM` and `hybrid_qnm(model, quantum_options={"sample_chunk_size": 32})`.

- Each metric-vector product accumulates chunks under the globally normalized sample weights so parameter and weight derivatives remain exact.
- JAX runs a rematerialized scan; PyTorch loops over native tensor blocks.
- Changing `sample_chunk_size` preserves checkpoint identity up to floating-point accumulation differences.

## Stateless spectral step details

`spectral_step` runs in three stages:

1. Solve `(G + damping * I) * d = gradient` using scale-stable native CG.
2. Reshape `d` into caller-declared circuit-semantic matrix blocks and mix each block with its Frobenius-matched active partial polar factor. Zero singular subspaces stay inactive. If mixing is nonfinite or fails gradient alignment, fall back to `d`.
3. Bound the Euclidean step norm to `min(learning_rate * ||d||, max_step_norm)`.

`proposal.natural` certifies the original damped CG solve rather than the mixed step. Run parameter updates under `torch.no_grad()` because SVD derivatives are piecewise smooth at rank transitions.

References: [Quantum Natural Muon (November 2026)](https://arxiv.org/abs/2611.10105) and [Quantum Natural Gradient](https://arxiv.org/abs/1909.02108).

## Stateful distance-aware Quantum Natural Muon

```python
import torch
import openqml as oq

a, b = oq.Parameter("a"), oq.Parameter("b")
circuit = oq.Circuit(2).ry(a, 0).cx(0, 1).rz(b, 1)
metric = oq.quantum_metric(circuit, parameters=("a", "b"))
theta = torch.tensor([0.3, 0.4], dtype=torch.float64, requires_grad=True)

optimizer = oq.DistanceAwareQNM(
    metric,
    ((1, 2),),
    damping=0.01,
    momentum=0.9,
    initial_radius=0.01,
    distance_growth=0.1,
    max_step_norm=0.05,
)
state = None

bindings = dict(zip(metric.parameters, theta.unbind(), strict=True))
loss = oq.expectations(circuit, [oq.PauliString("ZI")], bindings, backend="torch").sum()
gradient = torch.autograd.grad(loss, theta)[0]

result = optimizer.step(bindings, gradient, state=state, backend="torch")
with torch.no_grad():
    theta.sub_(result.step)
state = result.state
```

`DistanceAwareQNM` implements Algorithm 1 of [Quantum Natural Muon](https://arxiv.org/abs/2611.10105) with an optional alignment guard:

- **Fisher convention**: solves `(F + damping * I) * u = gradient` with `F = 4 * G` (set `damping` in the `F` scale).
- **Momentum and polar mixing**: updates `m = momentum * prev_m + (1 - momentum) * u` and applies active polar mixing across multirow `block_shapes` (single-row blocks do not redistribute singular values).
- **Trajectory trust radius**: caps displacement at the smallest of three limits:
  - `learning_rate * ||m||`
  - `initial_radius + distance_growth * max_distance` (`max_distance` tracks peak distance from initial weights)
  - `max_step_norm`
- **Alignment guard**: with `alignment_guard=True`, any direction without positive gradient alignment restarts from `u`.
- **State and scheduling**: `DistanceAwareState` holds detached initial weights and momentum together with step counters and configuration identity. Pass a scalar `learning_rate` override for scheduling (including `0.0`) or `metric_reducer` for distributed reductions.

## Joint PyTorch training

Use [`hybrid_qnm` with `HybridTrainer`](hybrid-training.md#joint-adamw-and-quantum-natural-muon-hybrid_qnm) to optimize classical and quantum parameters together with automatic microbatch capture and DDP geometry reduction.
