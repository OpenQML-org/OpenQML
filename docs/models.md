# Models and Estimators (`openqml.qml`)

[README](../README.md) · [Deep Learning](deep-learning.md) · [Hybrid Training](hybrid-training.md) · [Stateful & Generative Models](frontier-models.md) · [Quantum AI](quantum-ai.md) · [Runtime](runtime.md)

OpenQML provides drop-in quantum layers for deep learning frameworks alongside NumPy tabular estimators and structured `HybridArchitecture` builders. Layers act on the last feature axis. Classifier probability columns follow the fitted `classes_` order.

## High-Level Layers and Estimators

| Interface | Role | Framework Export |
| --- | --- | --- |
| `QuantumLinear` / `HybridLinear` | Linear quantum layer (`residual=True` by default) | `to_torch` / `as_jax` / `as_flax` |
| `QuantumResidualBlock` / `HybridResidualBlock` | Pre-LayerNorm residual block (`residual_scale=0.2`) | `to_torch` / `as_jax` / `as_flax` |
| `HybridMLP` | Multi-layer hybrid MLP (`num_layers=2`) | `to_torch` |
| `QuantumFeatureMap` | Feature transformer and `kernel_matrix` builder | NumPy |
| `QuantumClassifier` / `HybridClassifier` | Tabular classifier (`fit` / `predict_proba` / `score`) | NumPy |
| `QuantumRegressor` / `HybridRegressor` | Tabular regressor (`fit` / `predict` / `score`) | NumPy |
| `Model` | Array-based trainer with `save` and `Model.load` | NumPy |

Use `list_models()` and `create_model(name)` to inspect or instantiate registered architectures by name.

### Drop-in framework layers

```python
from torch import nn
from openqml import QuantumLinear, QuantumResidualBlock


def build_model(features, *, outputs, seed=None):
    width = features.shape[-1]
    return nn.Sequential(
        QuantumResidualBlock(width, seed=seed).to_torch(),
        QuantumLinear(width, outputs, seed=seed).to_torch(),
    )
```

### Tabular estimators and feature maps

Supply `epochs` and `lr` when constructing either tabular estimator. The higher-level `Model` can infer hidden width from input and output dimensions, and circuit width and depth from the feature count. If you omit the learning rate, the model uses the inverse square root of its parameter count. Set a seed to reuse the same initialization.


```python
from openqml import QuantumClassifier, QuantumFeatureMap, QuantumRegressor


def fit_table(train_x, labels, values, test_x, *, epochs, lr, width, seed=None):
    settings = dict(epochs=epochs, lr=lr, seed=seed)
    clf = QuantumClassifier(**settings).fit(train_x, labels)
    reg = QuantumRegressor(**settings).fit(train_x, values)
    fmap = QuantumFeatureMap(out_features=width, seed=seed).fit(train_x)
    return clf, reg, fmap.kernel_matrix(test_x, train_x)
```

## Structured Architectures (`HybridArchitecture`)

`HybridArchitecture` defines a model specification once. Call `architecture.build(framework)` with `"torch"` or `"jax"` or `"flax"` to compile it with identical parameter names and depth schedules across frameworks.

```python
from openqml import HybridArchitecture

arch = HybridArchitecture.transformer(16, 8)
torch_model = arch.build("torch")
jax_model = arch.build("jax")
```

In the table below, `B` is batch size and `C` is input feature width (`D` is output width).

| Family | Constructor | Input Shape | Default Output |
| --- | --- | --- | --- |
| Image convolution | `HybridArchitecture.convolutional(C, D)` | `[B, H, W, C]` | `[B, D]` |
| Temporal convolution | `HybridArchitecture.convolutional(C, D, spatial_dims=1)` | `[B, T, C]` | `[B, D]` |
| Quantum Transformer | `HybridArchitecture.transformer(C, D)` | `[B, T, C]` | `[B, T, D]` |
| Quantum graph network | `HybridArchitecture.graph_network(C, D)` | Graph tensor dict | `[B, D]` |

Convolution and graph models default to masked mean readout. Set `readout_pooling="none"` for per-position or per-node predictions (`"sum"` and `"first"` are also supported). Hidden width stays fixed inside the residual stack. Control residual stack depth with `depth` and circuit depth with `QuantumCellSpec.depth`.

For stateful and generative architectures (including KAN and quantum diffusion), see [frontier-models.md](frontier-models.md).

## Convolution

Convolutional blocks apply one shared trainable quantum filter across every 1D or 2D window. Residual blocks preserve spatial resolution. Window projections can be dense or MPO depending on the architecture policy.

- **Padding and dilation**: Supports dilation with `same` or `circular` padding; temporal models also support causal padding.
- **QCNN pooling**: The default `qcnn` cell alternates shared `SU(4)` convolution blocks with controlled pooling. Discarded wires drop out of all subsequent gates and readouts, implementing a partial trace without postselection. Use `bond_qubits` to set the retained width.
- **Alternative cells**:
  - `hardware-efficient`
  - `multiscale`
  - `residual-channel`
- **Standalone circuit primitives**: `QuantumLayer.qcnn` and `QuantumLayer.feature_circuit` expose the underlying circuits directly.
- **Bounded workspace**: Window gathering runs in chunks instead of unfolding an entire image into one patch tensor. Tune workspace via `chunk_size` on `OperatorSpec.convolution`. Use `readout_pooling="none"` for causal sequence prediction.

## Attention

`HybridArchitecture.transformer(C, D)` supports three attention kernels:

### Gaussian attention (default)

Separate quantum query/key/value branches share circuit topology with independent encoders and variational weights, computing multi-head Gaussian attention `softmax(-||q - k||^2 / sqrt(d))`.

- PyTorch rewrites this into augmented Q/K/V tensors and delegates to fused SDPA kernels when device and dtype permit. Queries are chunked to bound forward workspace.
- JAX runs natively inside the differentiable JAX graph and exposes its own `jax-gpu` candidate (`profiles["jax-gpu"]`) independently of PyTorch.

### Linear attention (`attention="linear"`)

Uses positive quantum feature maps with sufficient statistics `S = sum(phi(k) outer v)` and `z = sum(phi(k))`, evaluating `y = phi(q) S / (phi(q) z + eps)` without allocating an `N x N` score matrix. Causal mode uses chunked prefix sums; noncausal mode uses global sufficient statistics. Linear and Gaussian modes define distinct kernels.

### State attention (`attention="state"`)

Uses one shared quantum encoder per token for both similarities and values, cutting quantum row evaluations from three independent branches to one shared bank regardless of head count. Configure heads and depolarization via `OperatorSpec.state_attention`.

- Each head learns a CPTP Pauli channel through four softmax probabilities followed by fixed depolarization, defining a positive semidefinite Hilbert-Schmidt overlap kernel `k_h(x, y) = mean_q Tr(E_h(rho_q(x)) E_h(rho_q(y)))`.
- Measured Bloch vectors are projected onto the physical unit ball; fixed depolarization keeps exact-state denominators positive.
- The default QCNN exposes complete local X/Y/Z readouts. Custom cells must expose complete unit-coefficient local X/Y/Z triples.

### Masking and positions

- Set `causal=True` to block future-token access.
- Pass `{"x": features, "mask": valid_tokens}` for padded sequences (`True` marks valid tokens; all-masked outputs are zero).
- Sinusoidal positions are enabled by default; set `positional=False` when permutation equivariance is required.

## Graph Networks

Graph models consume a dictionary of framework tensors without constructing a dense adjacency matrix:

| Field | Shape | Purpose |
| --- | --- | --- |
| `nodes` | `[B, N, C]` | Node features |
| `edge_index` | `[B, E, 2]` | Signed `(source, destination)` indices |
| `edge_features` | `[B, E, F]` | Optional edge attributes (declare `edge_features=F`) |
| `node_mask` | `[B, N]` | Optional valid-node mask |
| `edge_mask` | `[B, E]` | Optional valid-edge mask (required for `-1` padding) |
| `positions` | `[B, N, d]` | Node coordinates (required when `geometric=True`) |

Node and edge counts can vary across batches without changing parameter shapes. Duplicate edges contribute separately, and empty edge sets are allowed. Invalid active indices raise eagerly in PyTorch; inside JAX compilation they produce nonfinite outputs that the integrated trainer rejects before any optimizer update.

### First-order message passing (`order=1`)

The default `order=1` path runs sparse `O(E)` message passing. One shared quantum circuit processes endpoint features together with optional edge features and squared inter-node distance. Sparse sum/mean scatter aggregation is permutation equivariant, and distance-only geometry is invariant to rigid motions. The network outputs scalar node features rather than updated coordinates.

### Second-order pair states (`order=2`)

`HybridArchitecture.graph_network(C, D, order=2)` lifts sparse graphs to persistent ordered-pair states `[B, N, N, H]` (`O(B N^2 H)` storage and `O(B N^3 H)` contraction) with memory admission checks prior to allocation.

- Initial pair features combine both endpoint nodes with summed edge features and diagonal equality (no node identifiers are added).
- Each block evaluates one circuit per pair and contracts learned factors `M_ij,c = sum_k L_ik,c R_kj,c`, avoiding a circuit evaluation per `(i, k, j)` triple.
- Default invariant readout concatenates mean pair and mean diagonal features; `readout_pooling="none"` returns `[B, N, N, D]`.
- Set `input_lift="graph-pairs"` to mix pair-graph and pointwise blocks.
- While finite-width factorized layers do not inherit a full 3-WL theorem, functional tests confirm `order=2` separates a 6-cycle from two triangles with identical node features (which standard 1-WL message passing cannot distinguish).

## Controlled Open-System Layers (`LindbladPlan`)

`LindbladPlan` defines a piecewise-constant Lindblad generator over Hamiltonian controls (`[batch, time, H]`) and nonnegative dissipation rates (`[batch, time, J]`), ordered as Pauli jumps followed by selected amplitude-damping sites.

- **Exact local CPTP evolution (`evolve`)**: Accepts scalar or per-interval durations with an optional density carry and interval mask. Noncommuting terms use second-order symmetric splitting; commuting generators compose directly without splitting. Returns trajectory readouts alongside the final density (`4**n` storage) and an induced trace-norm splitting bound (excluding floating-point roundoff). Set `tolerance` to reject coarse grids before allocation and increase `substeps` to tighten the bound.
- **Uncertainty propagation (`uncertainty_bound`)**: Propagates absolute `coefficient_errors` and `rate_errors` via the Duhamel/contraction inequality (adding optional `initial_error` and `numerical_error`) to return a final trace-norm bound and per-Pauli-observable error bounds.
- **Framework layers**: `plan.torch_layer(input_features)` and `plan.flax_layer(input_features)` project time-series inputs into Hamiltonian controls and positive softplus rates. Master arithmetic uses float32/float64 without building a dense Liouvillian, supporting second derivatives plus Torch checkpointing (with plan/readout validation) and JAX scan rematerialization. Readouts describe simulated trajectories rather than noninvasive hardware measurement sequences.

## Sparse Pauli-Transfer Execution

Set `native_execution="pauli-transfer"` (or `QuantumLayer.from_spec(spec, execution_method="pauli-transfer", backend="torch")`) for exact compiled sparse Pauli transfers in PyTorch or JAX or Flax.

- Topology compiles once per execution view; all observables share propagation frontiers across batched bindings.
- Exponentially growing frontiers are rejected explicitly rather than truncated silently.
- Supported differentiable local noise channels:
  - Bit flip
  - Phase flip
  - Depolarization
  - Phase damping
  - Amplitude damping (maps `Z` to `(1 - p) Z + p I`)
- All channel probabilities must lie in `[0, 1]`, including on wires outside the readout. Resets and discarded measurements use exact local adjoints. Classical feedback and custom Kraus operators use the density-matrix engine.
- When a backend declares `deterministic_expectations=True`, identical rows within a single call are merged while preserving distinct input cotangents and accumulating shared weight gradients. Finite-shot QPUs keep independent estimates.

## Composition and Custom Operators

- **Mixing blocks**: Pass a tuple of `OperatorSpec` objects via the `operators` argument of `HybridArchitecture` to combine layer families (pointwise / convolution / attention / graph). Operators preserve hidden shape and use the gated residual SwiGLU block. Set `positional=False` when pairing graph and attention blocks to preserve symmetry.
- **Custom operators**: Subclass `NetworkOperator` and register it with `register_network_operator("org.operator", cls)`. Inspect registered names via `list_network_operators()` (existing names cannot be overwritten). Supported hooks:
  - `validate` and `validate_metadata`
  - `input_width` and `row_chunks`
  - `roles` (assigns independently owned quantum encoders and weights)
  - `declare` (registers extra parameters into the same optimizer groups)
  - `apply`
- **External circuit cells**: Pass any `LayerSpec` (including circuits imported via `LayerSpec.from_program`) into `QuantumCellSpec.from_spec(layer_spec)`. Fixed quantum filters may have an empty parameter list. Custom cells serialize circuit IR and observable metadata as JSON; re-register custom operator names before loading saved architectures.

## Training and Workload Planning

All model families use the shared trainers in [deep-learning.md](deep-learning.md). Input dictionaries and labels must share batch dimension `B`. The default input selector looks for `nodes` or `x` or `inputs` (or the first feature tensor); pass `input_selector` for custom batch structures. JAX and Flax losses return one scalar per batch example.

External `QuantumLayer` instances support `gradient_method="batched-shift"` to pack forward readouts and derivative stencils before the first result. See [hybrid-training.md](hybrid-training.md) and [runtime.md](runtime.md) for QPU submission accounting.

To plan compute and memory explicitly before training:

```python
def plan_training(architecture, inputs, microbatch_samples):
    metadata = architecture.input_metadata(inputs)
    return architecture.schedule(metadata=metadata, microbatch_samples=microbatch_samples)
```

Integrated trainers build this schedule before each update, accounting for circuit call counts across windows/tokens/edges along with checkpoint recomputation and provider limits. A plan built without `metadata` assumes a bootstrap workload rather than a full-dataset forecast, and forward workspace checks exclude autodiff tapes.

## Technical Reading

- Xie et al., [Controlled Quantum-Classical Dynamics](https://doi.org/10.1103/7lsx-ssjl), *PRL* **136**, 010402 (2026)
- Kraft et al., [Generator Uncertainty Propagation](https://doi.org/10.1103/s96t-n8tx), *PRX* **16**, 031037 (2026)
- Angrisani et al., [Local-Noise Pauli Propagation](https://doi.org/10.1103/fb28-wlv2), *PRX Quantum* (2026)
