# Native quantum geometry

Quantum geometry measures how parameter updates change prepared quantum states. `QuantumMetricPlan` computes the Fubini-Study metric for pure unitary states. `quantum_fisher` builds a `QuantumFisherPlan` for mixed density matrices produced by noise channels or measurements and resets. Both plans expose matrix-free metric-vector products and damped natural-gradient solves plus spectral updates on native PyTorch and JAX tensors.

Bind parameters in the exact order declared by the plan using scalar bindings or a shared sample axis (with optional sample weights). Each solve prepares inputs once and batches state evolution across samples. For the explicit SLD-QFIM used in HQ-QID continual-learning studies, see [Quantum AI](quantum-ai.md#hq-qid-closed-loop-studies).

| Method | Output |
| --- | --- |
| `native_matvec(bindings, vector, backend="torch")` | Exact real Fubini-Study metric times `vector` |
| `native_natural_gradient(bindings, gradient, backend="torch", damping=1e-2)` | Native update direction with a damped-system residual certificate |
| `spectral_step(bindings, gradient, block_shapes=((1, 2),), backend="torch")` | Bounded spectral-natural displacement with the original CG certificate |
| `DistanceAwareQNM(plan, block_shapes).step(bindings, gradient, state=state, backend="torch")` | Stateful quantum Fisher momentum with active polar mixing and a trajectory displacement bound |

## Pure-state metric and Nyström preconditioning

The pure-state metric is `G = Re(J* (I - |psi><psi|) J)` with quantum Fisher information `F = 4 * G`. Forward and reverse native autodiff compute `G * v` directly without materializing a parameter-by-parameter matrix. Real and imaginary state coordinates share the same JVP/VJP convention in PyTorch and JAX. Projecting out radial and phase tangents removes global-phase gauge directions. Independent circuit factors contribute additive metrics even with reused or nonlinear parameter expressions. This path computes exact simulator geometry rather than finite-shot QPU hardware estimation.

With PyTorch and JAX, bindings and directions stay on device inside the differentiation graph. Pure-state storage scales exponentially with the largest connected circuit factor. Workspace estimates cover primal and JVP/VJP states for the active sample batch while compiler buffers and allocator pools plus autodiff tapes carry separate overhead.

### Bounded Nyström preconditioner

Pass `preconditioner_rank=r` to enable a bounded Nyström preconditioner for natural-gradient solves and `DistanceAwareQNM` across NumPy and PyTorch or JAX. For `p` parameters, `r` deterministic orthonormal cosine probes compute `Y = F * Omega` and `W = Omega^T * Y`. A regularized rank-space solve applies the damped low-rank inverse inside conjugate gradient (CG) with `O(p * r + r^2)` extra memory. Setting `preconditioner_rank=0` runs unpreconditioned CG.

Reported metric-product counts include the `r` setup products and the final residual check against the full damped system. Speedups depend on the metric spectrum and target tolerance. See [Frangella, Tropp and Udell, SIAM Journal on Matrix Analysis and Applications](https://doi.org/10.1137/21M1466244).

## Density-state Fisher geometry

`quantum_fisher(circuit, parameters=None, state_damping=1e-4)` prepares a `QuantumFisherPlan` for circuits containing noise channels or measurements and classical feedback. It exposes the same native metric-product and spectral interfaces as `QuantumMetricPlan`. `LayerSpec.fisher_plan(state_damping=1e-4)` selects the layer's ordered weight coordinates. Classical record bookkeeping compiles once into an immutable density register program and reuses it across solver calls.

For each independent connected factor, the plan solves the regularized Sylvester equation:

```text
(rho * L + L * rho) / 2 + state_damping * L = d_rho
```

It then pulls `L` back through the density-state Jacobian. Shared parameters accumulate additively across coordinates. Positive `state_damping` yields a regularized SLD metric whose zero-damping limit recovers the factor's quantum Fisher information. Regularization applies per factor rather than on one assembled product density.

An implicit linear-equation derivative differentiates through the Sylvester solve without differentiating eigenvectors at repeated eigenvalues (including maximally mixed states). PyTorch and JAX preserve first and higher native derivatives on device. Full-graph compilation of native PyTorch JVP geometry requires PyTorch 2.4 or later (PyTorch 2.2 runs eager native transforms). Keep in mind that `state_damping` regularizes the density equation while `damping` regularizes the outer parameter-space natural-gradient solve.

Final density states marginalize classical measurement records so the metric describes that quantum marginal (excluding classical information held only in recorded outcomes). Storage scales as `4**q` in the largest connected factor and Sylvester factorization scales cubically in state dimension. Call `plan.to_dict()` to inspect factor scope and workspace estimates.

`DistanceAwareQNM` accepts either plan type: pure-state plans use `F = 4 * Re(QGT)` while density plans supply their regularized SLD metric directly. Optimizer checkpoints record `state_damping` in their identity signature and reject mismatched geometry configurations.

## Streamed empirical geometry

Pass `sample_chunk_size=32` to `native_matvec` or `native_natural_gradient` or `spectral_step` (also supported on `DistanceAwareQNM` and via `hybrid_qnm(model, quantum_options={"sample_chunk_size": 32})`).

Each metric-vector product accumulates sample blocks under the original globally normalized sample weights so parameter and sample-weight derivatives remain exact. CG reuses staged bindings and weights across iterations. JAX executes via a rematerialized scan (padding repeats a valid final sample with zero mass) while PyTorch loops over native tensor blocks. Primal and JVP/VJP workspaces scale with the chunk size while input tensors and higher-order PyTorch tapes stay separate. Changing `sample_chunk_size` preserves checkpoint identity up to floating-point accumulation differences.

## Geometry-first spectral steps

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

`spectral_step` runs in three stages:

1. Solve `(G + damping * I) * d = gradient` using scale-stable native CG.
2. Reshape `d` into caller-declared circuit-semantic matrix blocks and compute their active partial polar factors while matching each polar factor's Frobenius norm to its source block before mixing (zero singular subspaces stay inactive). If spectral mixing is nonfinite or non-descending, fall back to the unmodified natural direction.
3. Cap the Euclidean step norm at `min(learning_rate * ||d||, max_step_norm)`.

`proposal.natural` certifies the original damped CG solve rather than the mixed or rescaled step. Because SVD is piecewise smooth at rank transitions, run parameter updates inside `torch.no_grad()` while native metric products keep higher derivatives. Choose `block_shapes` from the actual circuit parameterization. Classical parameter groups can keep their standard optimizer.

This stateless variant implements the active-polar mixing step from [Quantum Natural Muon (November 2026)](https://arxiv.org/abs/2611.10105) with an explicit alignment safeguard alongside the matrix-free metric convention from [Quantum Natural Gradient](https://arxiv.org/abs/1909.02108).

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
# Recompute bindings and loss gradients at the current parameters each step.
bindings = dict(zip(metric.parameters, theta.unbind(), strict=True))
loss = oq.expectations(circuit, [oq.PauliString("ZI")], bindings, backend="torch").sum()
gradient = torch.autograd.grad(loss, theta)[0]
result = optimizer.step(bindings, gradient, state=state, backend="torch")
with torch.no_grad():
    theta.sub_(result.step)
state = result.state
```

`DistanceAwareQNM` solves `(F + damping * I) * u = gradient` using `F = 4 * G` (choose `damping` in the `F` convention rather than the stateless `G` convention):

- Natural-space momentum updates as `m = momentum * previous_m + (1 - momentum) * u`.
- Active polar mixing applies over the declared matrix blocks of `m` (choose multirow blocks from the circuit layout because single-row blocks do not redistribute singular values).
- The trust radius equals `min(learning_rate * ||m||, initial_radius + distance_growth * max_distance, max_step_norm)` where `max_distance` tracks the largest observed distance from the initial parameter vector.
- The final displacement divides the mixed direction by `||mixed|| + normalization_epsilon`. With `alignment_guard=True`, any direction lacking positive gradient alignment restarts from `u`.

`DistanceAwareState` stores:

- Native initial parameters
- Momentum buffer
- Maximum observed distance
- `int32` step counter
- Circuit and configuration signature

Floating-point arrays detach between steps. Save and restore all fields into a matching circuit and parameter order. PyTorch and JAX retain native device placement and JAX can `jit` the state transition. `compile_compute` raises typed errors on invalid state at checked boundaries.

Pass an optional scalar `learning_rate` override for learning-rate scheduling (including `0.0`). Distributed callers can supply a `metric_reducer` that returns a matching native vector across ranks so all ranks solve one shared positive-semidefinite metric. This implements Algorithm 1 of [Quantum Natural Muon](https://arxiv.org/abs/2611.10105) with the optional alignment guard.

## Joint PyTorch optimization

Use [`hybrid_qnm` with `HybridTrainer`](hybrid-training.md#joint-adamw-and-quantum-natural-muon-hybrid_qnm) to optimize classical and quantum parameters together while capturing participating microbatches and reducing DDP geometry across ranks.
