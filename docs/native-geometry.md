# Native quantum geometry

`QuantumMetricPlan` computes metric-vector products, damped natural-gradient
directions, and optional spectral steps on PyTorch or JAX tensors. Use the
parameter order declared by the plan. Bindings can contain scalars or arrays
with one shared sample axis. Set `sample_weights` to give observations
different weights in the metric. Otherwise, all samples contribute equally.
Each solve prepares its inputs once and batches state evolution across samples.

Use the native plans below when the output must stay in a PyTorch or JAX tensor
graph. The [quantum AI research tools](quantum-ai.md#use-individual-components)
also expose a dense Fisher matrix and subspace utilities for small simulated
states and continual-learning experiments.

| Method | Result |
| --- | --- |
| `native_matvec(bindings, vector, backend="torch")` | Exact real Fubini–Study metric times a vector |
| `native_natural_gradient(bindings, gradient, backend="torch", ...)` | Native direction and a true damped-system residual certificate |
| `spectral_step(bindings, gradient, block_shapes=..., ...)` | Bounded spectral-natural displacement and the original CG certificate |
| `DistanceAwareQNM(plan, block_shapes, ...).step(...)` | Stateful quantum Fisher momentum, active polar mixing and a trajectory-dependent displacement bound |

`preconditioner_rank=r` enables a bounded Nyström preconditioner for NumPy,
PyTorch and JAX natural-gradient solves and the distance-aware optimizer.
For $p$ coordinates, $r$ deterministic orthonormal cosine probes form
$Y=F\Omega$ and $W=\Omega^T Y$. A regularized rank-space solve applies the
inverse of the damped low-rank approximation during conjugate gradient.
The additional storage is $O(pr+r^2)$. A rank of zero runs ordinary CG.
The reported metric product count includes the $r$ setup products and the
fresh residual check against the full damped system. The gain depends on the
metric spectrum, probe overlap and requested accuracy. [Frangella, Tropp and Udell, SIAM Journal on Matrix Analysis and Applications](https://doi.org/10.1137/21M1466244)

The metric is `G = Re(J* (I - |psi><psi|) J)`, with quantum Fisher information
`F = 4G`. Forward and reverse native differentiation evaluate `Gv` without a
parameter-by-parameter metric matrix. Real and imaginary state coordinates
share the same JVP/VJP convention in Torch and JAX. Projecting the radial and
phase tangents removes global-phase gauge directions. Independent circuit
factors contribute additive metrics, including reused and nonlinear parameters.
This is simulator geometry for unitary pure states; it does not estimate a
hardware QFIM from finite-shot QPU measurements.

Native tensors retain their device and differentiation graph. NumPy conversion
is not used for trainable bindings, gradients, metric products or directions.
The unitary pure-state representation still costs exponential storage in the
largest connected factor. Admission models conservative primal/JVP/VJP state
storage for the visible sample batch; compiler buffers, allocator pools, hidden transform
batch axes and autodiff tapes require separate application budgets.

## Density-state Fisher geometry

`quantum_fisher(circuit, parameters=None, state_damping=1e-4, ...)` prepares a
`QuantumFisherPlan` for noise channels, resets, measurements and classical
feedback. It exposes the same native product, natural-gradient and spectral
interfaces. `LayerSpec.fisher_plan(...)` selects its ordered weight coordinates.
Classical record bookkeeping is compiled once into an immutable density
register program and reused across native products and optimizer steps.

For each independent connected factor, the plan solves
`(rho L + L rho)/2 + state_damping*L = d_rho` and pulls `L` back through the
density-state Jacobian. Parameter reuse adds contributions in shared coordinates.
Positive state damping defines a regularized SLD metric; its zero-damping
limit is the factor's quantum Fisher information. Regularization is applied
factor by factor, rather than to a single assembled product density.

The Sylvester factorization uses an implicit derivative of its defining linear
equation. It avoids differentiating eigenvectors at repeated eigenvalues,
including the maximally mixed state. Torch and JAX retain native first and
higher derivatives; state and metric work stays on the selected device.
Full-graph compilation of native Torch JVP geometry requires Torch 2.4 or later.
Torch 2.2 uses eager native transforms.
`state_damping` regularizes the density equation, while `damping` regularizes
the outer parameter-space natural-gradient solve. They are separate controls.

Final density states marginalize classical measurement records. The metric
therefore describes that quantum marginal, including lost information after a
measurement or reset. It excludes information available only in recorded
outcomes. Density storage is exponential as `4**q` in the largest connected
factor and Sylvester factorization is cubic in its state dimension. Branch,
sample and memory admission still apply; no parameter-by-parameter metric is
materialized. `to_dict()` reports the selected scope and factor workspace.

`DistanceAwareQNM` accepts either geometry plan. Pure-state plans retain
`F=4*Re(QGT)`; density plans supply their regularized SLD metric directly.
Optimizer state includes the density damping in its identity and rejects
checkpoints from a different geometry configuration.

## Streamed empirical geometry

Pass `sample_chunk_size` to `native_matvec`, `native_natural_gradient` or
`spectral_step`. The same option is available on `DistanceAwareQNM` and through
`hybrid_qnm(..., quantum_options={"sample_chunk_size": 32})`.

Each product accumulates sample blocks using the original globally normalized
weights. It computes the full empirical metric, including its parameter and
sample-weight derivatives. CG reuses staged bindings and masses across its
products. JAX uses a rematerialized scan; Torch processes native tensor blocks.
JAX padding repeats a valid final input with zero additional probability mass.

The primal state/JVP/VJP workspace scales with the active block size. Input
storage, returned tensors, allocator pools and retained Torch higher-order
autodiff tapes remain separate costs. State storage is still exponential in the
largest connected circuit factor. Changing the block size preserves optimizer
checkpoint identity, with ordinary floating-point accumulation differences.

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

First solve `(G + damping I)d = gradient` using bounded, scale-stable native CG.
Then reshape the direction into caller-declared circuit-semantic matrix blocks,
compute their active partial polar factors and match each polar component's
Frobenius norm to its original block before mixing. Zero singular subspaces
remain inactive. The observed gradient alignment selects the unmodified natural
direction if spectral mixing is non-finite or non-descending. Finally, bound
the Euclidean displacement by `min(learning_rate * ||d||, max_step_norm)`.

`proposal.natural` certifies the original damped solve. It does not certify that
the mixed or rescaled step solves that linear system. Positive local alignment
and a displacement bound do not prove loss reduction for an arbitrary nonlinear
task or learning rate. SVD is piecewise smooth, with singular derivatives at
rank changes or repeated singular values; optimizer updates normally run under
`no_grad`. The native metric products retain ordinary higher derivatives.

Choose blocks from the actual circuit parameterization; arbitrary reshaping has
no claim to improve optimization. The metric describes the quantum state block,
not the Fisher information of an entire classical prediction head. Classical
parameter groups can retain their existing optimizer.

The stateless spectral method implements the geometry-first active-polar mixing mechanism described in
[Quantum Natural Muon (November 2026)](https://arxiv.org/abs/2611.10105), with an
explicit alignment safeguard. It is a stateless variant, excluding that paper's
momentum and trajectory-dependent distance schedule. The metric convention and
matrix-free products follow [Quantum Natural Gradient](https://arxiv.org/abs/1909.02108).
No universal convergence, speedup or quantum-advantage claim follows from these
implementation checks. GPU placement requires a real framework GPU runtime;
physical GPU validation is a separate hardware-runner test.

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

The stateful method solves `(F + damping I)u = gradient`, with `F=4G`.
This differs from the existing stateless `G` convention: damping must be
selected in the intended convention. Natural-space momentum is
`m = momentum * previous_m + (1-momentum) * u`. Active polar mixing acts on
the declared matrix blocks of `m`. The radius is
`min(learning_rate * ||m||, initial_radius + distance_growth * max_distance,
max_step_norm)`, and the displacement divides the mixed direction by its norm
plus `normalization_epsilon`. `max_distance` is the largest observed distance
from the initial parameter vector. With `alignment_guard=True`, a direction
without positive observed gradient alignment restarts from `u`.

`DistanceAwareState` contains native initial parameters, momentum, maximum
distance, an int32 step counter and a circuit/configuration signature. Its
floating arrays are detached between steps. Save and restore all fields;
configuration, parameter order and circuit identity must match. Selected
trainable coordinates are shared scalar bindings. Auxiliary features may have
one weighted sample axis. The caller owns parameter mutation and state lifetime.
Torch and JAX retain native placement; JAX can JIT the state transition.
`compile_compute` preserves typed invalid-state failures at checked boundaries.

The optional scalar `learning_rate` override supports scheduling, including zero.
`metric_reducer` accepts and returns a native vector of the same shape/dtype;
distributed callers must provide one common positive semidefinite metric to all
solve iterations. The integrated Torch optimizer supplies this reduction.

This implements the momentum and distance schedule in Algorithm 1 of
[Quantum Natural Muon](https://arxiv.org/abs/2611.10105), with the documented
optional alignment safeguard. It does not establish convergence or faster
training for arbitrary tasks. A single-row block has no nontrivial polar
redistribution; choose meaningful multirow blocks from the circuit layout.

## Joint Torch optimization

Use [`hybrid_qnm` with `HybridTrainer`](hybrid-training.md#joint-adamw-and-quantum-natural-muon)
to train classical and quantum parameters, capture the participating feature
microbatches, reduce DDP geometry and resume both optimizer states together.
