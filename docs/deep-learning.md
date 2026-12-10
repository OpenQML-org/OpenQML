# Deep Learning with OpenQML


> **Scope Note**: Simulated small-qubit wrappers (`QuantumLinear`, `QuantumResidualBlock`, `HybridClassifier`, `HybridRegressor`) are retained as optional compatibility interfaces rather than drop-in replacements that outperform classical MLPs on CPU. For primary hybrid training with `torch.compile(fullgraph=True)`, AMP, and native JAX/XLA differentiation, use `UnifiedHybridLayer`, `TorchQuantumLayer`, `FlaxQuantumLayer`, `jax_quantum_apply`, and `CrossFrameworkQNode`.

OpenQML provides neural layers that work with PyTorch, JAX, and Flax using standard `in_features`, `out_features`, and `capacity` arguments (`QuantumLinear`, `QuantumResidualBlock`, `suggest_config`, and `embed_quantum_layer`).

## Neural Network Layers

### Capacity Presets

Each high-level layer accepts `capacity="small" | "medium" | "expressive"`, trading off nonlinear mixing width against forward-pass latency:

| Capacity | Internal Bottleneck (`latent_dim`) | Mixing Blocks | Typical Use |
| --- | --- | --- | --- |
| `"small"` | 4 | 1 | Low-latency inference, fast prototyping |
| `"medium"` | 6 | 2 | Default for tabular and MLP blocks |
| `"expressive"` | 8 | 3 | Higher-order nonlinear interactions |

Call `suggest_config(in_features, out_features, latency_budget_ms=10.0)` to pick a preset from tensor dimensions and a latency target.

### `QuantumLinear` and `QuantumResidualBlock`

- `QuantumLinear(in_features, out_features, *, capacity="medium", residual=True, bias=True, seed=None)`: linear layer with an optional residual skip projection.
- `QuantumResidualBlock(dim, *, capacity="medium", residual_scale=0.2, seed=None)`: pre-LayerNorm residual block computing `x + residual_scale * QuantumLinear(LayerNorm(x))`.
- Both layers expose `.forward(x)` (NumPy), `.summary()`, `.to_torch(dtype=None)`, `.as_jax()`, and `.as_flax()`.

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock, suggest_config

cfg = suggest_config(in_features=16, out_features=16, latency_budget_ms=8.0)

net = nn.Sequential(
    nn.Linear(16, 16),
    QuantumResidualBlock(16, capacity=cfg.capacity, seed=42).to_torch(),
    QuantumLinear(16, 4, capacity="small", residual=False, seed=42).to_torch(),
)

x = torch.randn(16, 16)
y = net(x)
y.sum().backward()
```

### Replacing a Linear Layer in an Existing PyTorch Model

`embed_quantum_layer(model, target_layer=None, *, capacity="medium", residual=True, seed=None)` replaces a `nn.Linear` layer in place (defaulting to the second-to-last `nn.Linear` when `target_layer=None`), preserving input/output shapes and copying the existing linear weights onto the residual shortcut:

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.GELU(), nn.Linear(8, 2))
embed_quantum_layer(mlp, capacity="medium", residual=True, seed=7)

optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-2)
```

### JAX and Flax Usage

```python
import jax
import jax.numpy as jnp
from openqml import QuantumLinear, QuantumResidualBlock

# Functional JAX: (params, apply_fn) compatible with jax.grad and optax
params, apply_fn = QuantumLinear(8, 4, capacity="small", seed=0).as_jax()
loss_fn = lambda p, x: jnp.mean(apply_fn(p, x) ** 2)
grads = jax.grad(loss_fn)(params, jnp.ones((4, 8)))

# Flax Linen module
flax_block = QuantumResidualBlock(8, capacity="small", seed=0).as_flax()
variables = flax_block.init(jax.random.PRNGKey(0), jnp.ones((4, 8)))
out = flax_block.apply(variables, jnp.ones((4, 8)))
```

### Standalone NumPy Estimators & Feature Maps

For tabular tasks without PyTorch or JAX, use `QuantumClassifier`, `QuantumRegressor`, and `QuantumFeatureMap` directly with NumPy arrays (see [Models & Estimators](models.md)).

## `HybridArchitecture` and Progressive Training

When you want explicit control over hybrid block composition, progressive depth curricula, MPO projections, or custom quantum cells, use `HybridArchitecture`. It defines the hybrid blocks, quantum cells, projection representations, parameter layout, and resource policy once; PyTorch, JAX, and Flax execute the same program with the same canonical parameter names.

## Model composition

Each hybrid block has two pre-normalized, gated residual branches:

```mermaid
flowchart TD
    X[Features] --> N[RMS normalization]
    N --> P[Window / token / edge projection]
    P --> Q[Quantum branches]
    Q --> D[Convolution / attention / aggregation]
    D --> A[Gated residual]
    X --> A
    A --> F[Normalized SwiGLU branch]
    F --> Y[Gated residual]
    A --> Y
```

A stem maps input features to a fixed hidden width; the final readout maps that
width to logits or task features. Leading batch/token dimensions are preserved.
`projection_policy="auto"` chooses an MPO when it uses fewer parameters than a
dense map. `bond_dimension` controls MPO capacity; `"dense"` and `"tensor-train"`
pin a representation. Fewer parameters do not guarantee lower GPU latency.

`QuantumCellSpec` selects multiscale, residual-channel, shared QCNN, full-width
feature or portable custom circuits. `OperatorSpec` defines pointwise,
convolution, attention or graph composition; see the [model interfaces](models.md).
Pass one specification for every block, or a tuple with one per block.
Hybrid blocks exchange classical feature tensors. A residual-channel cell keeps
its quantum data register across its internal sublayers and implements
`rho_next = (1-p) rho + p U rho U†`, with `p = sin(alpha/2)²`. Controlled
RY/RZ/RZZ gates and one resettable ancilla implement this channel without
postselection. Multiscale cells use disentanglers and configurable retained spaces.

`HybridArchitecture.depth` is allocated hybrid depth. `QuantumCellSpec.depth`
is quantum depth within a cell. These are independent capacity controls.
`resource_profile()` reports parameters, projection choices, quantum circuits
and storage estimates before training; `max_parameters` and `max_memory_mb`
control admission without imposing a fixed qubit ceiling.

## Parameters and progressive training

All blocks have their parameters allocated before optimizer construction.
`active_depth` changes execution, not ownership or parameter shapes. Gates start
at zero, so activating a previously frozen block initially preserves the model
function. Gates receive gradients first; quantum branch weights begin learning
once the gates open. This is an initialization strategy, not a general absence
of barren plateaus.

`DepthSchedule(((0, 1), (100, 2), (200, 4)))` activates one, two and four blocks
at those counts of successful optimizer updates. Skipped nonfinite updates do
not advance the curriculum. Inactive Torch parameters retain `grad=None` and
are untouched by AdamW. JAX/Flax use `StagewiseOptimizer`: inactive blocks keep
both parameters and optimizer moments/counters unchanged, including weight decay.
Growing depth preserves old optimizer state and does not replace parameters.

| Framework | Build and ownership | Training |
| --- | --- | --- |
| PyTorch | `architecture.build("torch")`; one `ParameterDict` | `model.trainer(...)`, then `step(batch, loss(model, batch))` |
| JAX | `architecture.build("jax")`; `init(key)` returns a flat PyTree | `model.trainer(optimizer, loss(model, params, batch), key=...)`, then `step(batch)` |
| Flax | `architecture.build("flax")`; Linen `init`/`apply` with the same parameter names | `module.trainer(..., variables=...)`; trained parameters remain usable in `module.apply(trainer.variables, inputs)` |

Torch accepts a scalar mean or per-example loss; JAX/Flax training losses return
one value per example. Microbatches accumulate into one optimizer update.
Quantum and classical gradient norms are reported separately before clipping.
Torch supplies role-based optimizer groups, including a separate quantum
learning rate and no automatic angle decay. Other optimizers can be supplied;
Optax transforms with callable parameter labels work with the stagewise groups.

`model.make_train_step(...)` provides pure JIT-compatible JAX/Flax updates for
callers managing their own distributed loop. Compile a new update function at
a curriculum boundary and retain the existing parameter/optimizer trees.
Torch DDP supports progressive training with `find_unused_parameters=True` and
`static_graph=False`. The existing global sample weighting handles unequal
local batch sizes.

`trainer.save(path)` stores the architecture identity, active depth, curriculum,
parameters, optimizer state and update counters. Torch also saves its RNG state;
JAX/Flax use an atomic, pickle-free NPZ checkpoint and validate the initialized
optimizer tree. Recreate the same optimizer transform when loading. Dataset
position and stochastic state owned by a custom loss/data loader remain caller-owned.

## Execution and optimization

Set `native_execution="pauli-transfer"` on `HybridArchitecture` to compile exact
batched sparse Pauli transfers for native Torch/JAX cells. It is useful when
restricted observables have small propagation frontiers; growth beyond explicit
work/memory limits raises an error. Other native choices are `auto`, `pauli`,
`planned` and `tensor-network` (with bounded shared-contraction reuse enabled).
Torch layers prepare transfer index/sign constants on their construction device
once; moving a layer remains valid and direct plans can call `prepare_torch(like)`.
This selects a local algorithm; QPU routes still
execute source circuits and quoted numerical gradients.

For restricted unitary compilation, `fuse_pauli_rotations(circuit)` returns a
signed Clifford-frame fusion report with before/after resources. It crosses only
commuting Pauli rotations and fixed Clifford gates, retaining barriers and full
global phase. `optimize(...,pauli_fusion=True)` and a layer's
`optimization_options={"pauli_fusion":True}` with `optimize=True` enable the pass
in training. `max_pauli_work` bounds its search; this is not an optimal synthesis
or a complete [Symphony](https://arxiv.org/abs/2608.11579) implementation.

`architecture.schedule(scheduler=..., workload=...)` plans the entire active
network. It combines per-cell nondominated hardware choices under shared cost,
latency and readout-error constraints; it can select different devices for
different blocks. A bounded Pareto search prevents exponential planning growth.
The forecast counts controlled-gate shift recipes, measurement groups, sequential
microbatch forward/backward phases, client chunk sizes and declared classical work.

The integrated trainers replan at update boundaries. Execution stays pinned
through every primal/pullback pair. Changing a route replaces a parameter-free
execution view; it preserves model parameters and optimizer state. Native
Torch transfers remain differentiable. JAX retains its native platform inside
a JIT graph and uses an explicit first-order numeric bridge for other devices.
Quote sources should identify calibration revisions without changing for every
telemetry poll; unchanged routes reuse compiled execution views.
With a `BudgetLedger`, integrated trainers reserve the native and declared
classical cost before an update; QPU calls reserve their refreshed quotes at
submission. Failed updates retain reservations. Direct model calls and custom
training loops own their native accounting. These are forecast reservations,
not reconciled cloud invoices.

Block rematerialization reduces native activation storage. It is disabled for
external QPU calls so backward does not resubmit stochastic jobs. A Torch
`tensor_mesh` and calibrated `interconnect` connect admitted unitary cells to
the internal contraction executor; mixed-state cells remain local. Tensor ranks share
canonical parameters and use separate data-parallel groups. Tensor-parallel
checkpoints use one file per global rank and require the matching topology.
A pinned tensor mesh uses caller-owned distributed accounting. Automatic
single-device budget/deadline profiles are rejected for this mode.

Exact circuit/mixed-state cost can still grow exponentially with entangled
width. A shallow retained space or low MPO bond rank constrains expressivity.
Choose retained width, bond rank and circuit depth together with the task's
validation loss, gradient diagnostics and available execution budget.

The gated identity initialization follows [ReZero](https://arxiv.org/abs/2003.04887).
Quantum residual channels draw on [postselection-free quantum residual networks,
2026](https://arxiv.org/abs/2604.06866); standalone `DeepQuantumPlan.grow` uses the
identity-embedding principle studied in [progressive depth training,
2026](https://arxiv.org/abs/2607.16800). These research results are not performance
guarantees for every architecture built with the library.
