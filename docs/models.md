# Models and Estimators


> **Scope Note**: Simulated small-qubit wrappers (`QuantumLinear`, `QuantumResidualBlock`, `HybridClassifier`, `HybridRegressor`) are retained as optional compatibility interfaces rather than drop-in replacements that outperform classical MLPs on CPU. For primary hybrid training with `torch.compile(fullgraph=True)`, AMP, and native JAX/XLA differentiation, use `UnifiedHybridLayer`, `TorchQuantumLayer`, `FlaxQuantumLayer`, `jax_quantum_apply`, and `CrossFrameworkQNode`.

OpenQML provides two levels of modeling interfaces:

1. High-level layers and tabular estimators (`QuantumLinear` / `HybridLinear`, `QuantumResidualBlock` / `HybridResidualBlock`, `HybridMLP`, `QuantumFeatureMap`, `QuantumClassifier` / `HybridClassifier`, `QuantumRegressor` / `HybridRegressor`, and the `create_model` / `list_models` factory) for tabular ML, PyTorch, JAX, and Flax workflows.
2. Structured hybrid architectures (`HybridArchitecture`, `Model`, `LindbladPlan`) for explicit control over convolution, attention, graph message passing, and open-system dynamics.

## High-Level ML Models and Estimators

| Interface | Style | Key Methods |
| --- | --- | --- |
| `QuantumLinear` / `HybridLinear(in_features, out_features, capacity="medium", residual=True)` | Linear layer | `.forward(x)`, `.to_torch()`, `.as_jax()`, `.as_flax()`, `.summary()` |
| `QuantumResidualBlock` / `HybridResidualBlock(dim, capacity="medium", residual_scale=0.2)` | Pre-LayerNorm residual block | `.forward(x)`, `.to_torch()`, `.as_jax()`, `.as_flax()`, `.summary()` |
| `HybridMLP(in_features, hidden_dim, out_features, num_layers=2, capacity="small")` | Multi-layer hybrid MLP | `.forward(x)`, `__call__(x)`, `.to_torch()` |
| `QuantumFeatureMap(in_features, out_features=None, capacity="medium")` | Scikit-learn transformer | `.fit(X)`, `.transform(X)`, `.fit_transform(X)`, `.kernel_matrix(X1, X2=None)` |
| `QuantumClassifier` / `HybridClassifier(in_features=None, n_classes=None, capacity="medium", epochs=30, lr=0.05)` | Tabular classifier | `.fit(X, y)`, `.predict(X)`, `.predict_proba(X)`, `.score(X, y)` |
| `QuantumRegressor` / `HybridRegressor(in_features=None, out_features=1, capacity="medium", epochs=30, lr=0.05)` | Tabular regressor | `.fit(X, y)`, `.predict(X)`, `.score(X, y)` |
| `create_model(architecture, **kwargs)` / `list_models()` | Model-zoo factory | Instantiates `moe`, `moe_transformer`, `mamba`, `sequence`, `graph_layer`, `gnn`, `latent_attention`, `reasoner`, `memory`, `sequence_memory`, `neuro_symbolic`, `topology` |
| `Model(task="regression" \| "classification" \| "forecast", ...)` | High-level PyTorch/JAX/Flax trainer | `.fit(x, y)`, `.predict(x)`, `.evaluate(x, y)`, `.save(path)` / `Model.load(path)` |

### Quick Tabular Example

```python
import numpy as np
from openqml import QuantumClassifier, QuantumRegressor, QuantumFeatureMap

rng = np.random.default_rng(42)
X = rng.normal(size=(80, 4))
y_cls = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y_reg = np.sin(X[:, 0]) + 0.5 * X[:, 1]

clf = QuantumClassifier(in_features=4, n_classes=2, capacity="small", epochs=20, seed=42).fit(X[:60], y_cls[:60])
reg = QuantumRegressor(in_features=4, capacity="small", epochs=20, seed=42).fit(X[:60], y_reg[:60])
fmap = QuantumFeatureMap(in_features=4, out_features=6, capacity="small", seed=42)
K = fmap.fit(X[:20]).kernel_matrix(X[:20])

print(f"Accuracy: {clf.score(X[60:], y_cls[60:]):.3f}, R^2: {reg.score(X[60:], y_reg[60:]):.3f}, K shape: {K.shape}")
```

## Structured Hybrid Architectures

External `QuantumLayer` instances support `gradient_method="batched-shift"`
to pack forward readouts and their derivative stencil before the first result.
See [hybrid training](hybrid-training.md) and [runtime](runtime.md) for the Jacobian-memory
tradeoff, Torch/JAX transforms and QPU submission accounting.

For KAN, recurrent memory, Born generators, autoregressive sequence models and
quantum-state diffusion, see [Stateful and generative models](frontier-models.md).

The model families use `HybridArchitecture` and share parameter names, depth
curricula, optimizers, checkpoints and execution planning across PyTorch, JAX
and Flax. Constructors return architecture specifications; call
`architecture.build("torch" | "jax" | "flax")` to select tensor ownership.

| Model | Constructor | Input | Default output |
| --- | --- | --- | --- |
| Image convolution | `HybridArchitecture.convolutional(C, D)` | `[B,H,W,C]` | `[B,D]` |
| Temporal convolution | `convolutional(C,D,spatial_dims=1)` | `[B,T,C]` | `[B,D]` |
| Quantum Transformer | `HybridArchitecture.transformer(C,D)` | `[B,T,C]` | `[B,T,D]` |
| Quantum graph network | `HybridArchitecture.graph_network(C,D)` | graph tensor dictionary | `[B,D]` |

Convolution and graph constructors use masked mean readout. Set
`readout_pooling="none"` for per-position/node predictions; `sum` and `first`
are also available. Hidden width stays fixed inside the residual stack.
`depth` controls hybrid depth and `QuantumCellSpec.depth` controls circuit depth.

## Controlled open-system layers

`LindbladPlan(num_qubits, hamiltonians=..., pauli_jumps=..., damping_qubits=...)`
defines a piecewise-constant Lindblad generator. Hamiltonian controls have shape
`[...,time,H]`; nonnegative dissipation rates have shape `[...,time,J]`, with
Pauli jumps followed by the selected amplitude-damping sites. `evolve` accepts
scalar/per-interval durations, an explicit density carry and an interval mask.
It returns all readouts, the final density and a trace-norm splitting bound.

Each local propagator is an exact completely positive trace-preserving map.
Symmetric splitting gives second-order convergence for noncommuting terms;
commuting supported generators use exact composition without repeated splitting,
including Pauli dissipators and independent local decay. The conservative
bound uses the induced trace-norm generator estimate, matching the two series
through second order and summing local remainders by CPTP contraction. It
excludes floating-point roundoff. `tolerance` rejects an inadequate discretization
before allocating the time evolution. Increase `substeps` to tighten it.

`uncertainty_bound(coefficient_errors, rate_errors, durations, ...)` propagates
absolute parameter-error envelopes with the Duhamel/contraction inequality.
`initial_error` and `numerical_error` add initial-state and splitting uncertainty.
The result contains the final trace-norm bound and each Pauli observable's
operator-norm-scaled error. Both compared generators must use this operator
family and be CPTP. Statistical coverage of the supplied envelopes is external.

`plan.torch_layer(input_features)` and `plan.flax_layer(input_features)` project
time-series features into Hamiltonian controls and positive softplus rates.
Their native parameters train with ordinary framework optimizers. Torch
checkpoints validate the plan/readout identity. Evolution supports second
derivatives, Torch non-reentrant checkpoints and JAX scan/rematerialization.
Master arithmetic uses float32/float64; density storage still scales as `4**n`.
No dense Liouvillian is constructed. Readouts describe a simulator trajectory;
they do not implement a hardware sequence of noninvasive measurements.

Related methods: Xie et al., *PRL* **136**, 010402 (2026),
[controlled quantum–classical dynamics](https://doi.org/10.1103/7lsx-ssjl), and
Kraft et al., *PRX* **16**, 031037 (2026),
[generator uncertainty propagation](https://doi.org/10.1103/s96t-n8tx).
The interface provides controlled dynamics and conditional deterministic
envelopes; the papers' full stochastic environments, statistical estimators
and hardware protocols are outside this implementation.

## Convolution

The same trainable quantum filter is applied to every spatial window. 1D/2D
windows support dilation and same/circular padding; causal padding is available
for temporal models. Residual blocks preserve spatial resolution. A window
projection can be dense or MPO according to the architecture policy.

The default `qcnn` cell alternates shared SU(4) convolution blocks with
controlled pooling. Discarded wires do not participate in subsequent gates or
readouts, implementing a partial trace without postselection. Retained width is
controlled by `bond_qubits`. `hardware-efficient`, `multiscale` and
`residual-channel` cells can also be selected. `QuantumLayer.qcnn(...)` and
`QuantumLayer.feature_circuit(...)` expose the circuit primitives separately.

Window gathering is chunked; it does not unfold the entire image into one large
patch tensor. `OperatorSpec.convolution(chunk_size=...)` controls this workspace.
For causal sequence prediction use `readout_pooling="none"`; a mean readout
summarizes the entire sequence.

## Attention

Independent quantum query, key and value branches share circuit topology, with
separate encoders and variational parameters. Multi-head Gaussian attention
uses `softmax(-||q-k||²/sqrt(d))`. PyTorch expresses this as augmented Q/K/V
tensors and delegates to SDPA, enabling fused kernels when the device and dtype
support them. Queries are chunked to bound forward score workspace.

JAX models admit their own `jax-gpu` candidate from JAX's active platform,
independently of Torch installation. Configure its time/price profile under
`profiles["jax-gpu"]`; this keeps framework-specific observations separate.
Native JAX GPU execution stays in the differentiable JAX graph.

`attention="linear"` uses positive quantum feature maps with
`S=sum(phi(k) outer v)`, `z=sum(phi(k))`, and `y=phi(q) S/(phi(q) z+epsilon)`.
It avoids an `N x N` score matrix. Causal mode uses chunked prefix sums;
noncausal mode uses global sufficient statistics. Linear and Gaussian modes
define different kernels. They are not interchangeable accuracy guarantees.

`causal=True` prevents future-token access. Pass
`{"x": features, "mask": valid_tokens}` for padding (`True` means valid).
All-masked token outputs are zero. Sinusoidal positions are enabled by default;
set `positional=False` when permutation equivariance is required.

## Graph messages

Graph inputs are dictionaries of framework tensors:

| Field | Shape | Meaning |
| --- | --- | --- |
| `nodes` | `[B,N,C]` | Node features |
| `edge_index` | `[B,E,2]` | Signed integer `(source,destination)` indices |
| `edge_features` | `[B,E,F]` | Optional, with `edge_features=F` declared |
| `node_mask` | `[B,N]` | Optional valid nodes |
| `edge_mask` | `[B,E]` | Optional valid edges; required for `-1` padding |
| `positions` | `[B,N,d]` | Required with `geometric=True` |

A shared quantum circuit processes source/destination features, optional edge
features and squared inter-node distance. Sparse sum/mean scatter aggregation
is equivariant to node relabeling; graph readout is permutation invariant.
Distance-only geometry is invariant to translation, rotation and reflection.
The model outputs scalar node features, not updated geometric coordinates.
Duplicate edges contribute separately. Empty edge sets are permitted.

Node and edge counts may change without changing parameter shapes. Graph
batches use padding and masks; no dense adjacency matrix is constructed. Invalid
active indices raise eagerly; inside JAX compilation they produce nonfinite
graph outputs, which the integrated trainer rejects without an optimizer update.

## Shared features and higher-order structure

`HybridArchitecture.transformer(C,D,attention="state")` uses one trainable quantum
encoder per token for similarities and values. `OperatorSpec.state_attention`
controls heads, causality, positions, chunk size and depolarization. The default
QCNN exposes a complete local X/Y/Z readout. Custom cells must expose complete,
unit-coefficient local X/Y/Z triples; several measured qubits are supported.

Each head learns a CPTP Pauli channel through four softmax probabilities, followed
by fixed depolarization. Its kernel is the mean local Hilbert–Schmidt overlap
`k_h(x,y)=mean_q Tr(E_h(rho_q(x)) E_h(rho_q(y)))`. The feature representation
`[1,lambda_x*r_x,lambda_y*r_y,lambda_z*r_z]/sqrt(2Q)` gives this kernel exactly.
Sufficient statistics compute normalized attention without pairwise overlap
circuits or an N×N score matrix. Causal mode uses prefix statistics. Quantum row
evaluations fall from three independent branches to one shared bank, independent
of head count. This changes model capacity and parameterization; it does not
preserve arbitrary independent Q/K/V circuits.

Measured Bloch vectors are projected to the physical unit ball, introducing bias
for noisy estimates. The kernel is positive semidefinite and nonnegative; fixed
depolarization keeps nonempty exact-state denominators positive. Computation
remains hybrid; each head's kernel is defined by local reduced states and
classical sufficient statistics.

`HybridArchitecture.graph_network(C,D,order=2)` lifts sparse graph inputs to
persistent ordered-pair states `[B,N,N,H]`. Initial features include both nodes,
summed edge multiplicity/features, diagonal equality and optional squared distance.
No node identifiers are added. Each block evaluates one circuit per pair and
contracts learned factors as `M_ij,c=sum_k L_ik,c R_kj,c`. The quantum feature bank
feeds both factors and the local branch, avoiding a circuit per `(i,k,j)` triple.
This is a higher-order update, rather than ordinary local edge aggregation.

The default invariant readout concatenates mean pair and mean diagonal features.
`readout_pooling="none"` returns pair predictions `[B,N,N,D]`. Padding, repeated
edges, geometric invariance and parameter ownership follow the shared model.
`input_lift="graph-pairs"` permits pair-graph and pointwise blocks; the first block
defines input edge/geometry fields. `order=1` keeps sparse O(E) messages. Pair
states need O(B N² H) storage; classical contraction costs O(B N³ H). Admission
checks occur before quadratic allocation, with no fixed node-count limit. The
finite-width factorized model does not inherit a full 3-WL theorem. A functional
regression separates C6 from two triangles with identical node features, which
ordinary 1-WL message passing cannot distinguish.

`native_execution="pauli-transfer"` selects exact compiled sparse Pauli transfers
for PyTorch/JAX/Flax cells. All observables share propagation frontiers; topology
is compiled once per execution view and bindings are evaluated in batches.
Compilation and batch memory have explicit limits. Exponentially growing
frontiers are rejected, never silently truncated. QPU routes retain source
circuits and their numerical gradient contract.

The same engine accepts bit flip, phase flip, depolarization, phase damping
and amplitude damping with differentiable probabilities. Use
`QuantumLayer.from_spec(spec, execution_method="pauli-transfer", backend="torch")`
or the native JAX layer. Reset and measurement with discarded outcomes use
exact local adjoints. For amplitude damping, a Z term becomes
`(1-p) Z + p I` on that wire. All declared channel probabilities must evaluate
in [0, 1], including on wires outside the readout. Transverse damping
derivatives can be singular at complete damping. Classical feedback and custom
Kraus data use the density engine. The method follows local-noise Pauli
propagation and shares sparse transfers across readouts.
[Angrisani et al., PRX Quantum (2026)](https://doi.org/10.1103/fb28-wlv2).

Numeric bridge forwards and shifted pullbacks merge identical rows only when the
backend declares `deterministic_expectations=True`. Gradients preserve distinct
input cotangents and accumulate shared weights. Reuse is bounded to each call;
no results survive parameter updates. Finite-shot QPUs keep independent estimates.
Forecasts conservatively budget unmerged rows: duplication is input dependent.

## Composition and extensions

Pass a tuple of `OperatorSpec` objects to `HybridArchitecture(operators=...)`
to mix pointwise, convolution, attention and graph blocks. Operators preserve
hidden shape and use the existing gated residual/normalized SwiGLU program.
Graph–attention composition should use `positional=False` to preserve symmetry.

Subclass `NetworkOperator` and register it with
`register_network_operator("organization.operator", implementation)`.
Implement `validate`, `input_width`, `roles`, `declare`, `apply`,
`validate_metadata` and `row_chunks` as needed. The context exposes `kernel`,
`project`, array helpers and block parameters. Quantum roles get independently
owned encoders/weights. Extra parameters use the declaration callback and join
the same optimizer groups and progressive state. `list_network_operators()` lists
registered names. Names cannot replace existing registrations.

`QuantumCellSpec.from_spec(layer_spec)` accepts a portable `LayerSpec`, including
circuits imported with `LayerSpec.from_program(...)` from supported quantum SDKs.
Fixed quantum filters may have an empty variational parameter list. Custom
cells serialize circuit IR and observable ownership as JSON. Operator code is
never stored in architecture metadata; register the same name/version before
loading a custom operator. Default architecture fingerprints are preserved across
compatible releases.

## Training and planning

All families use the [shared trainers](deep-learning.md). Data dictionaries and
labels must share batch dimension `B`. The default input selector recognizes
`nodes`, `x`, `inputs` or the first feature tensor; provide `input_selector` for
custom loss batches. JAX/Flax losses return one scalar per batch example.

For explicit planning, pass `metadata=architecture.input_metadata(inputs)` and
`microbatch_samples=...` to `architecture.schedule(...)`. Integrated trainers
do this before each update. Plans count windows, tokens, edges, independent
Q/K/V calls, tail chunks, provider limits and gradient submissions. Native
checkpoint recomputation is included in the default gradient work estimate. A routing
plan constructed without metadata assumes a bootstrap workload, not a measured
whole-dataset forecast. Forward workspace checks exclude autodiff tapes and
framework allocator reservations.
