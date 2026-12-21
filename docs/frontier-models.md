# Stateful and generative models

This section of OpenQML covers hybrid architectures with explicit internal quantum state or learned probability distributions. A recurrent `HybridArchitecture` carries a density matrix across steps. A conditional Born generator maps feature vectors to outcome probabilities. An autoregressive sequence model consumes shifted token features and predicts an outcome distribution at every position. These hybrid architectures are separate from OpenQML's native quantum AI stack (`openqml.quantumai`).

Build any of these models with PyTorch or JAX and Flax and manage the returned state explicitly across sequence chunks. See [progressive depth training](deep-learning.md#progressive-depth-training) for trainer configuration.

| Model | Constructor / Entry point | Quantum mechanism |
| --- | --- | --- |
| Quantum KAN | `HybridArchitecture.kan(input_features, output_features)` | Univariate reuploading activations with trainable frequencies and phases |
| Recurrent network | `HybridArchitecture.recurrent(input_features, output_features)` | Input-conditioned CPTP evolution of an explicit density carry |
| Conditional Born generator | `HybridArchitecture.generative(input_features, visible_qubits)` | Complete visible-register Born probabilities |
| Autoregressive sequence model | `HybridArchitecture.language_model(vocab_qubits)` | Dissipative quantum memory with a trainable multi-outcome POVM |
| Quantum-state diffusion | `QuantumDiffusionPlan` and `ChannelLayer` | Depolarizing forward process with a shared time-conditioned reverse channel |

For models with a density carry, pass the returned state between chunks of the same sequence. Pass `state=None` when starting an independent sequence. For standalone state encoding or measurement outside hybrid networks, see [Quantum AI components](quantum-ai.md#use-individual-components).

## Autoregressive sequence modeling

```python
import torch
import openqml as oq

architecture = oq.HybridArchitecture.language_model(
    vocab_qubits=8,
    memory_qubits=2,
    environment_qubits=1,
    hidden_features=16,
    depth=2,
)
model = architecture.build("torch")
device = next(model.parameters()).device
tokens = torch.randint(0, 256, (4, 12), device=device)
features = oq.shifted_tokens(tokens, 256, backend="torch", like=model.values["stem_weight"])
trainer = model.trainer(lr=1e-3, microbatch_size=2)
metrics = trainer.step(
    (features, tokens),
    lambda network, batch: oq.born_nll(network(batch[0]), batch[1], backend="torch"),
)
generated, carry = model.sample_tokens(16, prompt=tokens[:1], seed=7)
```

- `vocab_qubits=k` sets a vocabulary of `2**k` symbols. The default learned POVM supports vocabularies larger than the memory basis dimension. Passing `measurement="basis"` requires `memory_qubits >= k`.
- Teacher forcing places zero features at sequence start and feeds each prior token to predict the next token.
- For padded batches, pass the `[B, T]` mask to `shifted_tokens` and the model input dictionary as well as `born_nll` (masked IDs may use `-1`). Pass `reset_mask` to reset memory and start-of-sequence features at segment boundaries.
- In JAX and Flax, reduce token losses to one scalar per example via `born_nll(p, ids, backend="jax", reduction="none").mean(axis=-1)`.
- In generative and language constructors, `depth` counts prefix blocks before the probability head. The probability head stays active across every progressive depth stage even when zero prefix blocks are active.

## Explicit recurrent state

```python
import torch
import openqml as oq

network = oq.HybridArchitecture.recurrent(8, 2, depth=3).build("torch")
features = torch.randn(4, 6, 8)
next_features = torch.randn(4, 6, 8)
output, state = network(features, return_state=True)
next_output, state = network(next_features, state=state, return_state=True)
state = oq.detach_quantum_state(state)  # optional caller-selected BPTT boundary
```

Inputs have shape `[B, T, 8]` on the model device. The returned `state` maps block names to complex `[B, 2**m, 2**m]` density matrices for `m` memory wires. Passing `state` into the next chunk preserves gradients across chunk boundaries. Padding holds the current state and emits zeros; resets start from fresh memory. Incoming density matrices are validated and cleaned via Hermitian symmetrization and trace normalization to remove floating-point drift.

Each recurrent step appends a fresh pure environment and applies a shared SU(4)-based input-conditioned circuit before tracing out the environment. Optional gating forms an input-conditioned convex mixture with the identity channel so the CPTP map learns writing and forgetting. Ensemble readouts preserve the recurrent density carry.

### Parallel associative scans

Set `scan="parallel"` on recurrent or language constructors (or `method="parallel"` on `QuantumChannelPlan.scan`) to compose channels associatively. Parallel scan preserves values and gradients across gates and padding as well as segment resets:

- JAX executes via `lax.associative_scan`.
- PyTorch executes via batched prefix products.

Logarithmic composition depth increases arithmetic work and requires `O(B * T * 16**m)` superoperator storage. `max_work` and `max_memory_mb` reject oversized maps before allocation. Sequential density evolution remains the default. Benchmark both modes on your target device for your sequence length and memory budget.

### Streaming generation

Streaming generation prefills the prompt once and then advances each stage once per generated token. JAX uses an explicit PRNG key and compiled scan. Supported streaming prefix blocks are:

- Recurrent memory blocks
- Pointwise blocks
- Quantum KAN blocks

Stateless convolution and attention blocks require their own sequence context and cannot substitute a density carry.

## Measurements and generative heads

### Trainable POVM (`QuantumPOVMPlan`)

`QuantumPOVMPlan` builds positive measurement effects summing to identity through regularized Cholesky whitening of a complex operator frame with complete anchor effects. This avoids unstable eigenvector derivatives at degenerate frames. Outcome probabilities equal `Tr(E_y * rho)` with optional physical mixing toward the uniform distribution. There is no classical vocabulary projection or softmax layer after measurement. Frames are constructed inside the forward gradient graph on every call.

### Static Born heads and Quantum KAN

Static Born heads recover visible probabilities from the complete ordered Z basis via a fast Walsh transform without allocating an unused classical output layer or feed-forward head.

Quantum KAN evaluates a shared univariate quantum basis per input coordinate rather than assigning a separate circuit to every coordinate pair. Default single-qubit RX/RY/RZ activations are efficiently classically simulable and act as a trainable periodic basis inductive bias.

### Quantum-state diffusion

Quantum-state diffusion uses `ChannelLayer(QuantumChannelPlan(memory_qubits=2, environment_qubits=1))` as a shared time-conditioned denoiser:

- In PyTorch, invoke `layer(rho, layer.time_controls(t))`.
- In JAX and Flax, pass explicit parameters with `plan.time_controls(t, backend="jax", like=weights)`.

`process.loss(denoiser, rho0, integer_times, backend="torch", like=weights)` computes per-example Hilbert-Schmidt error against the preceding forward density state. `process.sample(denoiser, batch_size=4, backend="torch", like=weights)` initializes sampling from the maximally mixed state. The forward process depolarizes while fresh pure environments enable entropy removal in the reverse channel.

## Execution and resource boundaries

Explicit density carries run on native framework CPU or GPU devices. The runtime planner excludes QPUs before availability checks and cost pruning because the numeric QPU interface cannot transfer arbitrary density carries between calls.

`plan.unroll(weights, controls)` exports a bound circuit starting from the zero state with physical environment resets. Exported unrolls cover the final ungated channel sequence only and do not export:

- Incoming arbitrary density states
- Noninvasive intermediate readouts
- Convex gating mixtures
- Learned POVM measurement frames

Density-matrix storage scales exponentially in memory qubit count. Memory budgets cover primal buffers and descriptors while excluding autodiff tapes and allocator reserves plus communication overhead. Explicit carries do not support the distributed tensor mesh adapter. There is no fixed qubit ceiling; requested resources determine admission.

Continuous-variable models and fault-tolerant constructions as well as fully coherent quantum attention require dedicated execution primitives outside these discrete circuit families. Choose model architectures using held-out task metrics alongside the memory and latency profile of the chosen representation.
