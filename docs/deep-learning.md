# Deep learning with OpenQML

OpenQML lets you add quantum-classical computation to standard neural networks without replacing your training framework. `QuantumLinear` maps one feature width to another. `QuantumResidualBlock` preserves the input width. Both layers operate along the last feature axis and export directly to PyTorch or JAX and Flax.

For full multi-block models, `HybridArchitecture` separates parameter layout and resource policy from the framework implementation. The same architecture definition builds across supported backends with identical parameter names.

- [Model input shapes](models.md#structured-hybrid-architectures)
- [Gradients and optimizers](hybrid-training.md)
- [Models and estimators](models.md)

## How hybrid layers compute

A structured hybrid model maps classical features into circuit controls. After parameterized quantum evolution, the layer evaluates selected observables as expectation values (`Tr(O * rho)` for mixed states or `<psi | O | psi>` for pure unitary states). Classical projections and residual connections then combine those real-valued readouts with the rest of the network.

During backpropagation, the outer loss sends cotangents to both the classical branch and the quantum branch. Differentiation follows the active execution path:

- **Pure-state inverse sweeps**: reconstruct each preceding state with the adjoint gate to reduce activation storage.
- **Channel evolution**: differentiate through density-state evolution or supported Pauli-transfer paths.
- **External executors**: follow the sampling and gradient-query contract of the target backend.

Not every operation requires a full quantum state representation. The shared-state attention model computes local Hilbert-Schmidt overlaps after a learned Pauli channel and aggregates them with classical sufficient statistics. The convolution model reuses one quantum cell across spatial windows. The graph model reuses one cell across edges or ordered pairs. This design separates feature preparation cost from aggregation cost while keeping your framework optimizer in control.

## Neural network layers

### Circuit dimensions

Pass `circuit_shape=(width, depth)` explicitly to fix the circuit size. Omit it to infer dimensions from the input width. `suggest_config(in_features, out_features)` sets the width from the bit length of the feature count and chooses a binary reduction depth of at least one. Measure execution time on your target device before scaling up.

### `QuantumLinear` and `QuantumResidualBlock`

- `QuantumLinear(in_features, out_features)` projects features through a trainable nonlinear branch with an optional linear shortcut.
- `QuantumResidualBlock(dim)` applies layer normalization before its trainable branch and scales the branch output by `residual_scale`.

Both layers expose the same export interface:

- `.forward(x)` runs NumPy inference.
- `.summary()` returns the layer configuration.
- `.to_torch(dtype=None)` converts the layer into a PyTorch `nn.Module`.
- `.as_jax()` returns a `(params, apply_fn)` pair for functional JAX.
- `.as_flax()` returns a Flax Linen module.

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock, suggest_config

cfg = suggest_config(in_features=16, out_features=16)

net = nn.Sequential(
    nn.Linear(16, 16),
    QuantumResidualBlock(16, circuit_shape=cfg.circuit_shape, seed=42).to_torch(),
    QuantumLinear(16, 4, circuit_shape=(4, 1), residual=False, seed=42).to_torch(),
)

x = torch.randn(16, 16)
y = net(x)
y.sum().backward()
```

### Replace a linear layer in PyTorch

`embed_quantum_layer(model, target_layer=None)` swaps an existing `nn.Linear` layer in place while keeping its input and output dimensions. When `target_layer` is omitted, it selects the second-to-last linear layer (or the only linear layer if just one exists). With `residual=True`, the replacement copies the existing linear weights into its shortcut path.

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.GELU(), nn.Linear(8, 2))
embed_quantum_layer(mlp, circuit_shape=(6, 2), residual=True, seed=7)

optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-2)
```

### JAX and Flax

```python
import jax
import jax.numpy as jnp
from openqml import QuantumLinear, QuantumResidualBlock

# Functional JAX: (params, apply_fn) compatible with jax.grad and optax
params, apply_fn = QuantumLinear(8, 4, circuit_shape=(4, 1), seed=0).as_jax()
loss_fn = lambda p, x: jnp.mean(apply_fn(p, x) ** 2)
grads = jax.grad(loss_fn)(params, jnp.ones((4, 8)))

# Flax Linen module
flax_block = QuantumResidualBlock(8, circuit_shape=(4, 1), seed=0).as_flax()
variables = flax_block.init(jax.random.PRNGKey(0), jnp.ones((4, 8)))
out = flax_block.apply(variables, jnp.ones((4, 8)))
```

### NumPy estimators

For standalone NumPy workflows outside deep learning frameworks, see [models and estimators](models.md):

- `QuantumClassifier`
- `QuantumRegressor`
- `QuantumFeatureMap`

## `HybridArchitecture`

`HybridArchitecture` defines the block stack and resource policy once. PyTorch and JAX/Flax builds share the same parameter layout and parameter names.

### Block structure

A stem maps raw inputs to a fixed hidden width. The residual stack preserves leading batch and token axes. A final readout pools the configured positions and maps the hidden width to logits or task outputs.

Each hybrid block runs two pre-normalized gated residual branches:

1. Apply RMS normalization to the input features. Project the spatial windows (for images) or tokens (for sequences) or edges (for graphs) into the quantum branches. Combine the branch outputs with the configured operator and add a gated update to the input.
2. Normalize the updated features. Pass them through SwiGLU and add a second gated residual update.

### Projection policies

Control projection parameterization with `projection_policy` and `bond_dimension`:

- `"auto"` chooses an MPO projection when it uses fewer parameters than a dense map.
- `"dense"` pins a standard dense linear projection.
- `"tensor-train"` pins an MPO representation whose capacity is set by `bond_dimension`.

Fewer parameters do not guarantee lower GPU latency.

### Quantum cells and operators

Pass one `QuantumCellSpec` and one `OperatorSpec` to share across all blocks. You can also pass a tuple with one entry per block. Hybrid blocks exchange classical feature tensors at block boundaries.

Supported `QuantumCellSpec` types:

- **Multiscale**: uses disentanglers with configurable retained spaces.
- **Residual-channel**: keeps its quantum data register across internal sublayers using controlled RY/RZ/RZZ gates and one resettable ancilla without postselection. Each sublayer implements `rho_next = (1 - p) * rho + p * U * rho * U_dagger` with `p = sin(alpha / 2)^2`.
- **Shared QCNN**: reuses a shared convolutional quantum circuit.
- **Full-width feature**: operates across the full allocated width.
- **Portable custom circuit**: wraps a user-defined portable circuit.

Supported `OperatorSpec` compositions (see [model interfaces](models.md)):

- **Pointwise**
- **Convolution**
- **Attention**
- **Graph**

### Multi-qubit activation cells

`QuantumActivationPlan` accepts a scalar input and trainable rotation
frequencies across an explicit or automatically sized qubit register.
Readouts include X/Y/Z on individual sites followed by Pauli correlations in
increasing support size. The explicit register admits up to its complete
nonidentity Pauli basis. Default sizing keeps the requested readouts local.
Supply `entangling_edges` to choose connectivity (an empty tuple disables
entanglers) and `initial_frequencies` to initialize each reuploading layer.
The operation and memory budgets account for the resulting gates and
observable metadata. `QuantumCellSpec(kind="activation")` uses its declared
register and readout dimensions; existing one-qubit plans keep their original
rotation and readout order.

### Depth and resource profiling

`HybridArchitecture.depth` sets the allocated hybrid block count. `QuantumCellSpec.depth` sets the internal quantum circuit depth inside a cell. These two capacity controls are independent.

Call `resource_profile()` before training to inspect parameter counts and projection choices along with quantum circuit counts and storage estimates. Set `max_parameters` and `max_memory_mb` to enforce admission limits without imposing a fixed qubit ceiling.

## Progressive depth training

All block parameters are allocated before optimizer construction. `active_depth` changes which blocks execute without changing parameter ownership or shapes.

Gates initialize at zero. Activating a previously frozen block initially preserves the model function. Gates receive gradients first. Quantum branch weights begin learning once the gates open. This is an initialization strategy rather than a general guarantee against barren plateaus.

### Depth schedules

Pass `DepthSchedule(((0, 1), (100, 2), (200, 4)))` to grow `active_depth` by successful optimizer updates:

- Update `0`: 1 active block
- Update `100`: 2 active blocks
- Update `200`: 4 active blocks

Skipped nonfinite updates do not advance the curriculum. In PyTorch, inactive parameters retain `grad=None` and stay untouched by AdamW. In JAX and Flax, `StagewiseOptimizer` keeps both parameters and optimizer state (including moments and weight decay) unchanged for inactive blocks. Growing depth preserves existing optimizer state without replacing parameters.

### Framework trainers

| Framework | Build and ownership | Training loop |
| --- | --- | --- |
| PyTorch | `architecture.build("torch")` creates one `ParameterDict` | `model.trainer(optimizer)` then `trainer.step(batch, loss(model, batch))` |
| JAX | `architecture.build("jax")` where `init(key)` returns a flat PyTree | `model.trainer(optimizer, loss_fn, key=key)` then `trainer.step(batch)` |
| Flax | `architecture.build("flax")` with Linen `init` and `apply` sharing parameter names | `module.trainer(optimizer, loss_fn, variables=variables)` with weights usable in `module.apply(trainer.variables, inputs)` |

PyTorch accepts a scalar mean loss or a per-example loss. JAX and Flax training losses must return one value per example. Microbatches accumulate into a single optimizer update. Quantum and classical gradient norms are reported separately before clipping.

PyTorch provides role-based optimizer groups with a separate quantum learning rate and no automatic angle weight decay. Custom optimizers are also supported. Optax transforms with callable parameter labels work directly with stagewise groups.

### Custom loops and distributed training

Call `model.make_train_step(optimizer, loss_fn)` for pure JIT-compatible JAX and Flax updates in custom distributed loops. Compile a new update function at each curriculum boundary while keeping the existing parameter and optimizer trees.

PyTorch DDP supports progressive training with `find_unused_parameters=True` and `static_graph=False`. Global sample weighting handles unequal local batch sizes automatically.

### Checkpointing

`trainer.save(path)` stores the full training state:

- Architecture identity
- Active depth and curriculum schedule
- Model parameters
- Optimizer state and update counters

PyTorch also saves its RNG state. JAX and Flax write an atomic pickle-free NPZ checkpoint and validate the initialized optimizer tree on load. Recreate the same optimizer transform before loading. Dataset position and stochastic state owned by a custom loss or data loader remain caller-owned.

## Execution and optimization

### Native execution backends

Set `native_execution` on `HybridArchitecture` to choose the local simulation strategy for native PyTorch and JAX cells:

- `"pauli-transfer"`: compiles exact batched sparse Pauli transfers for restricted observables with small propagation frontiers. Growth beyond explicit work or memory limits raises an error.
- `"auto"`: selects a native execution path automatically.
- `"pauli"`: runs Pauli-based evaluation.
- `"planned"`: runs the planned local executor.
- `"tensor-network"`: runs tensor-network contraction with bounded shared-contraction reuse enabled.

PyTorch layers prepare transfer index and sign constants once on their construction device. Moving a layer across devices remains valid. Direct execution plans can also call `prepare_torch(like)`.

This setting controls local simulation only. QPU routes still execute source circuits and quoted numerical gradients.

### Pauli rotation fusion

For restricted unitary compilation, `fuse_pauli_rotations(circuit)` returns a signed Clifford-frame fusion report with before-and-after resource counts. The pass crosses only commuting Pauli rotations and fixed Clifford gates while retaining barriers and global phase.

Enable the pass in training using either option:

- Call `optimize(circuit, pauli_fusion=True)` directly.
- Set `optimize=True` with `optimization_options={"pauli_fusion": True}` on a layer.

`max_pauli_work` bounds its search. This pass is not an optimal circuit synthesizer or a complete [Symphony](https://arxiv.org/abs/2608.11579) implementation.

### Multi-device scheduling and budgets

`architecture.schedule(scheduler=scheduler, workload=workload)` plans the active network across available devices. It combines per-cell nondominated hardware choices under shared limits on cost and latency as well as readout error. Different blocks can target different devices. A bounded Pareto search prevents exponential planning growth.

The schedule forecast accounts for:

- Controlled-gate shift recipes
- Measurement groups
- Sequential microbatch forward and backward phases
- Client chunk sizes
- Declared classical work

Integrated trainers replan at update boundaries while keeping execution pinned across every primal and pullback pair. Changing a route swaps a parameter-free execution view without disturbing model parameters or optimizer state. Native PyTorch transfers remain differentiable. JAX stays on its native platform inside a JIT graph and uses an explicit first-order numeric bridge for external devices.

Quote sources should identify calibration revisions rather than changing on every telemetry poll so unchanged routes reuse compiled execution views.

With a `BudgetLedger`, integrated trainers reserve native and declared classical cost before each update. QPU calls reserve refreshed quotes at submission. Failed updates retain their reservations. Direct model calls and custom training loops own their native accounting. These entries are forecast reservations rather than reconciled cloud invoices.

### Rematerialization and tensor parallelism

Block rematerialization lowers native activation memory. It is disabled automatically for external QPU calls so backward passes do not resubmit stochastic jobs.

In PyTorch, a `tensor_mesh` with a calibrated `interconnect` connects admitted unitary cells to the internal contraction executor. The mesh determines parameter placement. Binary meshes use distributed tensor modes; nonbinary meshes use exact independent contraction slices. Supply `tensor_rank_weights` to request weighted slice execution on any mesh. Weights are one positive relative throughput per rank in row-major mesh order, derived from caller measurements rather than hardware assumptions. The `interconnect` may be a mapping with `compute_flops`, `memory_bandwidth`, `network_bandwidth` and `collective_latency` (compute FLOPs/s, bytes/s, bytes/s and seconds, respectively). Use identical model inputs and loss on all participating ranks. Mixed-state cells remain local. Tensor ranks share canonical parameters and use separate data-parallel groups. Tensor-parallel checkpoints write one file per global rank and require the matching topology on load. A pinned tensor mesh uses caller-owned distributed accounting and rejects automatic single-device budget or deadline profiles.

### Scaling considerations

Exact circuit and mixed-state simulation cost can still grow exponentially with entangled width. A shallow retained space or a low MPO bond rank limits expressivity. Tune retained width and bond rank together with circuit depth using validation loss and gradient diagnostics within your available execution budget.

## References

- Gated identity initialization follows [ReZero](https://arxiv.org/abs/2003.04887).
- Quantum residual channels draw on [postselection-free quantum residual networks (2026)](https://arxiv.org/abs/2604.06866).
- Standalone `DeepQuantumPlan.grow` uses the identity-embedding principle studied in [progressive depth training (2026)](https://arxiv.org/abs/2607.16800).
- Restricted Pauli rotation fusion references [Symphony](https://arxiv.org/abs/2608.11579).

These research results inform the implementation rather than guaranteeing performance for every architecture built with OpenQML.
