# Native hybrid quantum-classical training

Hybrid training in OpenQML runs inside your deep learning framework's own loss and optimization loop. PyTorch and Flax modules as well as functional JAX layers expose quantum and classical parameters directly. On supported local paths, gradients flow through quantum readouts to both circuit weights and upstream layer features. Supported transforms and precision depend on the selected backend.

Start with the [layer examples](deep-learning.md#neural-network-layers). For external hardware execution and shifted gradient costs, see [runtime dispatch](runtime.md#cost-aware-training).

## Reversible sparse gradients

PyTorch, JAX and Flax quantum layers accept `gradient_method="pauli-rewind"` for exact first-order expectation training on supported unitary circuits. When no backend is specified, this selects the CPU simulator bridge. Rust processes batches of bindings and weighted observable cotangents in parallel when the native library is installed. It propagates an observable backward and reconstructs its support during the reverse sweep rather than storing dense quantum states or repeating one shifted circuit per parameter.

```python
from openqml.qml.interfaces.torch import QuantumLayer


def make_sparse_layer(spec):
    return QuantumLayer.from_spec(spec, gradient_method="pauli-rewind")
```

The external bridge supports reverse-mode gradients with respect to inputs and weights, as well as first-order directional derivatives. JAX can compile the surrounding computation with `jit`; the simulator call itself remains a host callback, not a GPU-native XLA operation. Choose a native tensor backend for higher derivatives. Exact sparse support may still grow exponentially, in which case the plan raises a resource error. This option does not truncate Pauli terms or alter the objective.

The `MPSBornMachine.sample` method uses the same right-canonical measurement kernel as the simulator, with `backend="auto"` and workload-based CPU threading by default. Its output remains an int8 binary array. Seeds select independent joint samples in row order; the sequence of draws differs from older column-by-column versions.

## Matrix-product layer differentiation

The CPU MPS training path uses the same logical wire mapping and variable-arity local contractions for forward expectations, adjoint VJP and directional JVP. Dense and sparse Pauli readouts retain the circuit's original wire order, including after nonlocal gates and logical SWAPs. The default bond limit is unset; routed tensor shapes and the compute memory policy determine admission. Input batches and independent reverse-mode observable costates are tiled according to available memory rather than imposing a fixed batch size or compressing the auxiliary states. The same policy is used by NumPy, PyTorch, JAX, and Flax interfaces. Scalar VJP and Fubini-Study geometry also support routed multi-wire unitaries. Auxiliary derivative ranks follow the actual local Schmidt dimensions and exact sums rather than a multiple of the forward bond cap. Unused wires can be excluded from scalar readout derivatives; insufficient workspace raises a resource error instead of silently truncating the auxiliary state.

Gradients and geometry agree with exact state evolution when no bond truncation occurs. A restricted bond or memory budget can make the result approximate; the reverse algorithm does not differentiate the truncation itself. Use the certified shifted-gradient interface below when explicit error bounds are required.

## Truncation bounds on decisions and gradients

For unitary layers backed by truncated tensor networks, OpenQML can certify individual classification decisions and weight gradients.

### Decision certification (`certify_class`)

`layer.certify_class(inputs, head=W, bias=b)` checks the winning class of an affine classifier applied to the layer's declared expectations. Rows of `W` correspond to classes and columns correspond to readouts (omitting `head` scores the readouts directly). Common Pauli terms cancel before simulation. The result reports the top candidate and a margin interval against each rival. It populates `label` only when every rival's upper score lies strictly below the candidate's lower score; ties or overlapping bounds return `label=None`.

### Certified vector-Jacobian products (`certified_vjp`)

`layer.certified_vjp(inputs, cotangents, absolute_error=1e-3)` contracts an output cotangent with the Jacobian at the current input and weights. Functional JAX layers take an explicit `weights` vector. Saved `LayerCheckpoint` objects expose both certification methods directly. A `LayerSpec` accepts named parameter bindings. A prepared `ReadoutPlan` reuses its causal cone across repeated parameter evaluations.

The shift engine combines weighted readouts and prunes inactive gates before applying each gate's parameter-shift rule with its local angle derivative. For parameter `k` with shift coefficients `a_ki` and certified readout errors `b_i`, the total gradient error is bounded by `sum_i |a_ki| * b_i`. The report returns parameter order and gradient values alongside absolute bounds and shifted evaluation counts. By default it raises if any coordinate exceeds the tolerance. These certified calls run on concrete NumPy MPS execution outside framework transforms. See [Wierichs et al., Quantum](https://doi.org/10.22331/q-2022-03-30-677).

## External data and bounded prediction

`Model.fit` and `Model.evaluate` accept both in-memory NumPy arrays and disk-backed `np.memmap` views. Before training, they scan inputs for finite values and verify that floating-point classification labels represent integers. Temporary scan buffers stay within 8 MiB (or any lower configured memory ceiling):

- `shuffle=False` streams contiguous batches.
- `shuffle=True` permutes row indices and gathers each batch.

Model weights and optimizer state along with framework activations carry separate memory costs. This path does not convert dense inputs into sparse storage.

`model.iter_predict(inputs, batch_size=256)` yields NumPy batches incrementally so you can write or aggregate outputs without holding all predictions in memory. Pass `output="probabilities"` for class probabilities. One-dimensional inputs retain a batch axis of length 1. Each batch validates on consumption so a malformed later batch can raise after earlier batches have yielded. Kernel scopes and PyTorch train/grad modes restore before each yield. Keep inputs and weights unchanged while iterating; concurrent training on the same model is unsupported.

Always supply your own data and keep training and validation splits separate when fitting preprocessing or selecting models.

## Hybrid training APIs

| API | Contract |
| --- | --- |
| `oq.torch.IQPQuantumLayer` / `oq.jax.IQPQuantumLayer` | Trainable local quantum readouts with broadcast leading input and weight axes |
| `oq.torch.HyperQuantumAdapter` / `oq.jax.HyperQuantumAdapter` | Per-input circuit hypernetwork with low-rank encoder and residual output preserving `(*batch_dims, features)` |
| `oq.flax.IQPQuantumLayer` / `oq.flax.HyperQuantumAdapter` | Flax Linen parameter ownership with standard Optax-compatible variable trees |
| `QuantumLayer.identity_blocks` | Paired forward-inverse initialization with independently trainable RZZ entanglers |
| `HyperQuantumAdapter.metric_product` | Exact prepared-state metric pullback on encoder coordinates via native JVP and VJP |
| `HyperQuantumAdapter.natural_gradient` | Damped matrix-free encoder solve with a recomputed residual check |
| `QuantumLayer` (`execution_method="auto"`) | Exact factor execution when dense admission fails and circuit components fit individually |

## Reversible Pauli gradients

`PauliRewindPlan` takes a unitary circuit and Pauli observables. It computes a
weighted expectation and its VJP together by propagating the observable,
then applying inverse gates to recover each intermediate. It stores the
newly reached Pauli words and gate metadata. The two sweeps avoid repeating
the circuit for each parameter occurrence, including shared angles and
nonlinear angle expressions.

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(1024).ry(angle, 1023).cx(1023, 0)
observable = oq.SparsePauliString(1024, {0: "Z"})
plan = oq.PauliRewindPlan(circuit, [observable], max_terms=256)
value, grad = plan.value_and_vjp({"angle": 0.3}, [1.0])

layer = oq.CrossFrameworkQNode(
    circuit, observable, backend="pauli_prop", diff_method="pauli_rewind"
)
```

`layer` accepts PyTorch tensors or JAX arrays. PyTorch uses an autograd
callback and JAX uses a first-order custom VJP compatible with `jax.jit`.
The callbacks pass entire batches to the Rust CPU kernel when available.
The kernel shares the gate and observable tables across examples and runs
independent bindings in parallel, subject to the workspace budget. Pass
`workers=1` for a serial run, or leave it unset to use the available CPUs.
The standalone plan accepts named array columns via `expectations` and
`vjp_batch`. The exact path is useful when the observable's support
stays sparse. The term, work and memory budgets fail explicitly on wider
expansions. This follows the reversible approach of
[Lin et al.](https://arxiv.org/abs/2607.15184).

### Normalize a measurement vector

`normalize_measurements(layer(inputs), norm="l2", min_norm=...)` normalizes
the observable dimension before a loss. It also accepts `norm="linf"` and
keeps NumPy, PyTorch and JAX arrays on their original backend. For shot-based
expectations, choose the denominator floor from the readout uncertainty.
The trainability result in [Tseng, Chen and Kao](https://arxiv.org/abs/2612.02989)
uses a Haar-random model. The practical effect depends on the ansatz and noise.

## Circuit hypernetworks and exact sparse readouts

`build_mps_brickwall_circuit` uploads all input features before each trained
block and keeps entanglers on neighboring wires. Feature vectors wider than
the register are loaded in consecutive blocks with alternating rotation
axes. Set `reupload=False` to upload the complete feature vector once.

`HyperQuantumAdapter` uses a two-body IQP readout family. A classical hypernetwork predicts circuit coordinates per input and a learned residual branch projects the readouts back into the feature tensor. Readouts and gradients run directly as native tensor operations. See [Circuit hypernetworks for quantum-augmented diffusion language models](https://arxiv.org/html/2609.24657v1).

The prepared circuit is:

```text
C = H^n * exp(-i / 2 * (sum(alpha_q * Z_q) + sum(omega_e * Z_i * Z_j))) * H^n
```

For a local Bloch axis `psi = (sin(polar) * cos(azimuth), sin(polar) * sin(azimuth), cos(polar))`, the exact zero-state expectation is:

```text
z_q = (psi_z * cos(alpha_q) - psi_y * sin(alpha_q)) * prod_{e incident q} cos(omega_e)
```

`IQPGraph` enforces a simple graph by rejecting self loops and duplicate edges. The default ring-and-chord graph has maximum degree 4. Degree buckets gather each incidence once without allocating a padded `n * max_degree` matrix. Both graph construction and readout evaluation scale with vertices and edges without statevectors or shot sampling (only floating-point roundoff remains). Noncommuting interiors and higher-body generators are outside this family. `graph.circuit()` exports the prepared state to standard OpenQML IR while readout axes stay an explicit output contract.

### Exact pairwise Z correlations

`graph.prepare_z_pairs(pairs)` builds exact computational-basis correlations for distinct wire pairs (defaulting to the graph edges). Evaluate with `plan.evaluate(coordinates, backend="torch")` or select NumPy or JAX. The trailing axis matches the requested pair order. Holding the two measured spins fixed collapses exterior neighbors into cosine products; shared neighbors contribute angle sums or differences while the direct edge between the two spins cancels. Work per pair scales with incident edges.

### Hypernetwork training and gradient variance

The hypernetwork encodes each input through a rank-limited bottleneck and outputs bounded single-site angles and coupling angles plus spherical readout axes. Residual scaling initializes small and nonzero so encoder gradients flow on step 1. Freezing a classical backbone is caller-controlled. Standard Adam or SGD or Optax updates the full hybrid model in one loop.

Under independent uniform-angle and uniform-sphere reference initialization, coordinate-gradient variance equals `1 / (3 * 2**degree(q))` (recorded explicitly in `graph.to_dict()`). This reference identity does not bound arbitrary task losses or learned hypernetwork distributions; high graph degree can still suppress gradients.

## Prepared-state geometry without state buffers

The IQP generators are distinct commuting X and XX Pauli words in the register basis. On the zero state, their means and distinct-pair covariances vanish so the real Fubini-Study metric on `(alpha, omega)` is `I / 4`. Given encoder Jacobian `J_b` on batch row `b`, the exact metric pullback onto encoder parameters is:

```text
G_encoder = sum_b (J_b^T * J_b) / (4 * B)
```

Native JVP followed by VJP applies `G_encoder` without materializing it. PyTorch vectors align with `adapter.encoder.named_parameters()`; JAX vectors align with `parameters["encoder"]`. Measurement axes and residual projection weights lie outside this prepared-state metric. This pullback is not the full classical task Fisher matrix.

`natural_gradient` solves `(G + damping * I) * d = gradient` using static damping and tolerance controls with a fixed iteration budget. All budgeted products execute through convergence masks (JAX uses `lax.fori_loop` to avoid unrolling per iteration) with zero per-iteration host synchronization or dense inversion. The return value provides native tensors for:

- Update direction
- Convergence flag
- Logical iteration count
- Actual matrix-vector product count
- Recomputed residual

Autodiff tapes and coordinate buffers still consume device memory. This specialization builds on [Quantum Natural Gradient, Quantum 4, 269 (2020)](https://arxiv.org/abs/1909.02108). Compare held-out loss under equal training budgets when choosing between this solver and Adam or SGD.

## Initialization and noisy layers

Paired initialization follows [Grant et al., Quantum 3, 214 (2019)](https://arxiv.org/abs/1903.05076). Each block allocates separate forward and reverse parameters initialized to opposite signs so variational action starts at identity while data encoding stays active. Local RY/RZ gates paired with independently trainable RZZ gates retain active entanglement as parameters update. [Identity-Paired Progressive Depth Training (2026)](https://arxiv.org/html/2607.16800v1) shows that fixed canceling CNOT rings cause permanent expressivity saturation; OpenQML avoids this by using trainable RZZ blocks and explicit depth schedules. Checkpoints always save actual learned values in source-parameter order.

General `QuantumLayer` execution preserves the full gate and noise IR. When dense admission fails under `execution_method="auto"`, native component execution groups connected quantum operands and classical feedback arms and evaluates admitted exact factors. This path supports higher derivatives and batched bindings in PyTorch and JAX while respecting explicit memory limits. Checkpointed dense runs never silently switch algorithms. A single large entangled component can still exceed memory.

## Framework and verification boundaries

Hybrid modules preserve leading batch and token axes along with device placement and native autodiff. PyTorch stores IQP readout indices as static device buffers. Trigonometric ops run in `float32` for low-precision PyTorch inputs and preserve `float64` when requested (enable JAX `x64` before creating `float64` parameters). With chunked readouts, budget separately for optimizer state and saved backward activations.

`tests/test_hybrid_training.py` verifies small dense references and higher-order derivatives alongside structured large-scale readouts and native metric solves plus compiled PyTorch and JAX execution. Benchmark throughput on your target device with your actual precision and batch size.

## Joint AdamW and Quantum Natural Muon (`hybrid_qnm`)

`hybrid_qnm` optimizes a complete PyTorch module. Classical parameters update with AdamW while active weights of native `QuantumLayer` submodules update with the stateful distance-aware quantum Fisher method:

- Unitary circuits use pure-state geometry.
- Noisy or dynamic circuits use regularized final-density SLD geometry configured via `fisher_options={"state_damping": 1e-4, "max_branches": 256}`. See [density-state geometry](native-geometry.md#density-state-fisher-geometry).

```python
import torch
import torch.nn as nn
import openqml as oq
from openqml.qml.interfaces.torch import HybridTrainer, QuantumLayer

circuit = (
    oq.Circuit(2)
    .ry(oq.Parameter("x0"), 0)
    .ry(oq.Parameter("x1"), 1)
    .ry(oq.Parameter("w0"), 0)
    .ry(oq.Parameter("w1"), 1)
    .cx(0, 1)
    .rz(oq.Parameter("w2"), 0)
    .rz(oq.Parameter("w3"), 1)
)


class HybridNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quantum = QuantumLayer(
            circuit,
            observables=[oq.PauliString("ZI"), oq.PauliString("IZ")],
            input_parameters=("x0", "x1"),
            weight_parameters=("w0", "w1", "w2", "w3"),
        )
        self.head = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.quantum(x))


model = HybridNet()
features = torch.randn(16, 2)
targets = torch.randn(16, 1)

optimizer = oq.hybrid_qnm(
    model,
    lr=1e-3,
    quantum_lr=0.02,
    block_shapes={"quantum": ((2, 2),)},
    quantum_options={"damping": 0.05, "momentum": 0.9},
)
trainer = HybridTrainer(model, optimizer, microbatch_size=16)


def objective(network, batch):
    batch_features, batch_targets = batch
    return (network(batch_features) - batch_targets).square().mean()


trainer.step((features, targets), objective)
trainer.save("training.pt")
optimizer.close()
```

### Geometry and DDP semantics

- Only forward calls participating in backward contribute to the empirical metric. Unused calls and inference passes are excluded.
- Captured feature snapshots span all participating microbatches until `step()` or `zero_grad()` and are admitted against shared compute budgets. Do not mutate inputs in place between forward and backward.
- Every captured feature row carries uniform mass independent of loss weighting. Classical layers shape the loss gradient without computing cross-block classical Fisher terms.
- With `DistributedDataParallel`, pass the wrapped model to `hybrid_qnm` and key `block_shapes` by wrapped module names (for example, `"module.quantum"`). Metric-vector products reduce across ranks by actual row count so each rank solves the same global Fisher system without gathering a dense matrix. `HybridTrainer` weights objectives by global sample count even across unequal rank batch sizes. All ranks must execute the same optimizer groups and collectives.
- Trainable quantum weights must be `float32` or `float64`. `HybridTrainer` supports AMP on surrounding classical layers and enforces finite-gradient checks before any parameter update. Quantum groups skip AdamW weight decay while supporting learning-rate schedulers and zero-rate freezing.
- Spectral block shapes must cover active coordinates in `weight_parameters` order (omitting `block_shapes` uses a single-row block retaining natural momentum without polar redistribution).
- `trainer.state_dict()` and `.save` / `.load` persist classical moments and quantum momentum along with trajectory distance and RNG state. Restore into a matching circuit and optimizer topology. Call `optimizer.close()` to remove hooks when replacing an optimizer. Capturable and fused or maximizing PyTorch optimizer options are outside this integration.

## Validation and early stopping

For Born-readout classifiers, `predict_proba` returns the circuit distribution and training maximizes observed-class likelihood with a finite log floor at zero probability. During inference, convolution accepts a single channels-last image or sequence; attention and quantum memory accept a single `[time, features]` sequence; `iter_predict` always preserves the batch axis.

The high-level `Model` wrapper provides held-out validation monitoring across PyTorch and JAX/Flax:

```python
import openqml as oq

x = [[0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5], [0.5, 0.6]]
y = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
model = oq.Model(hidden_features=8, depth=2)
model.fit(x[:4], y[:4], validation_data=(x[4:], y[4:]), epochs=50, patience=5)
print(model.best_epoch, model.evaluate(x[4:], y[4:]))
```

`min_delta` sets the minimum required loss drop. With `restore_best=True` and `patience` enabled, early stopping restores the full best-epoch state (parameters and optimizer state plus counters and RNG). Every attempted epoch remains in `history` with `val_loss` recorded. Repeated `fit` calls preserve optimizer state while starting a new monitoring window. For financial workflows, see [`openqml.finance`](finance.md).

## Wide-range numerical stability

Gradient norm diagnostics avoid overflow by using scaled reductions rather than squaring raw gradients directly:

- JAX uses native scaled reductions.
- CPU PyTorch `float32` leaves accumulate in `float64`; other PyTorch leaves use scaled reductions.
- PyTorch gradient clipping groups tensors by dtype for native foreach updates. Large finite gradients clip cleanly while nonfinite losses or gradients skip the optimizer step.

Native natural-gradient CG normalizes its right-hand side and reports the recomputed residual in original gradient units without materializing a dense metric or copying arrays to the host. The scaled sum-of-squares algorithm matches [LAPACK safe scaling](https://www.netlib.org/lapack/explore-html/d8/d76/group__lassq.html).

`QuantumReservoirComputer` chooses density-matrix evolution when its
eigensystem and working buffers fit memory, otherwise a stateful projective
MPS trajectory. Select `density`, `statevector`, or `mps` explicitly to control
the state representation. Trajectory backends reset the input wires and
retain the conditional memory state between observations; the trajectory
readout leak is not identical to the deterministic density-matrix channel.
The Pauli propagation backend supports full-input reset, but does not carry
a conditional quantum memory. Its readout is exact or raises if the
term workspace is insufficient. Memory capacity reports held-out lag
prediction capacity averaged over informative input channels; specify
`memory_lags` to control the horizon. The default horizon uses the available
sample count.

The MPS Krylov solver accepts the same ordered local Hamiltonian terms as
TEBD, admits the retained basis by actual tensor storage, and projects
nonadjacent terms without a fixed default bond ceiling.
