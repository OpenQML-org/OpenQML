# Quantum AI (`openqml.quantumai`)

[README](../README.md) | [Python API](api.md#quantum-ai-research-apis) | [Hybrid Training](hybrid-training.md) | [Compute Kernels](compute.md#dense-quantum-ai-kernels) | [Interoperability](interoperability.md#quantum-ai-circuit-export)

We pioneered a research and development approach to native quantum AI in which text is encoded directly into quantum states and quantum states themselves serve as weights. We are currently designing a native quantum AI model that differs from conventional Transformer and autoregressive architectures, aiming to perform learning and inference through quantum states, quantum channels, and measurements rather than attention mechanisms or token-by-token generation. OpenQML already supports training quantum-state weights represented as matrix product states (MPS), and we are investigating text classification, sequence generation, and variable-length string transduction. At this stage, experiments are conducted primarily in simulated quantum state spaces.

## Overview

| Model | Representation | Use Case |
| --- | --- | --- |
| `QuantumChannelLearner` | Learned unitary memory and readout isometry | Text or numeric data, class labels or output strings |
| `NativeQuantumStateAI` | Normalized `n`-qubit MPS per class prototype | Text or vector classification with quantum-state weights |
| `QuantumStateSequenceAI` | Joint MPS over input and output registers | Whole-register sequence readout without autoregression |
| `QuantumStateTransducer` | Shared four-register quantum state | Supervised variable-length string transformations |
| `FullQuantumAI` | Encoded MPS knowledge entries | Document and vector retrieval |
| `QuantumStateClassifier` | Regularized Bures barycenters | Classification over statevectors, density matrices, or circuits |
| `QuantumChannelProgram` | Trainable local CPTP network over named, variable-dimension registers | Learning and composing custom quantum processes |
| `QuantumChannelReadout` | Pulled-back POVM through noise and Petz recovery | Calibrated joint measurement under channel noise |

## Multiqubit execution

Research engines can share OpenQML's tensor-network and native Pauli kernels rather than forming a full-system dense matrix. The representation and numerical guarantees depend on the operation:

| Operation | Execution path | Result |
| --- | --- | --- |
| `MBQCClusterCognitionEngine.build_graph_state` | Local MPS gates with swap routing for arbitrary graph edges | Dense vector when admitted, or `TensorTrainState` |
| `MBQCClusterCognitionEngine.run_1d_gflow_teleportation` | Exact contraction of the four Pauli frames, with native sparse graph stabilizer verification | Born probabilities for the corrected logical output; all branch histories counted without enumerating them |
| `MonitoredMIPTMemory` | Canonical MPS gates, local Born collapse and Schmidt entropy | State and measurement records; cumulative per-split discarded weight |
| `MIPTCriticalCognitionEngine` | Streamed MPS trajectories, including odd system widths, with an entangled reference qubit | Entropy and feedback statistics |
| `QuantumEquilibriumPropTrainer` | Bond-three Hamiltonian MPO and two-site DMRG at zero temperature; exact dense Gibbs solver at positive temperature | Equilibrium gradient, solver name, preparation count and variational residual |
| `audit_quantum_magic` | Exact four-replica local tensor contraction for pure MPS | Stabilizer Rényi entropy without a global Pauli table |
| `CTQWMultiHopReasoner` | CSR Laplacian and Chebyshev recurrence for sparse adjacency input | Evolved amplitudes and Born scores |
| `LPDOState` | Canonical locally purified tensor network, with arbitrary local arity and Kraus rank CPTP channels | Trace, local Z moments, full-register Born probabilities or selected subsystem density matrices |
| `FeedbackQRCAndTDQELM` | Local Ising product-formula evolution on MPS or exact dense unitary | Local Z and adjacent ZZ features, measured feedback and ridge readout |

`MonitoredMIPTMemory` and `MIPTCriticalCognitionEngine` accept `backend="auto"`, `"dense"` or `"mps"`. Auto uses the memory-admitted dense path for small registers; specifying an MPS input or MPS controls selects the tensor-network path. `MonitoredMIPTMemory.run_trajectory(output="mps")` returns a tensor train that can be supplied as the next trajectory's initial state or passed directly to `bipartite_von_neumann_entropy` and `audit_quantum_magic`. Use `adaptation_weights` with shape `(depth, n)` for diagonal feedback or `(depth, n, n)` for fully connected feedback. Forgetting a measurement suppresses its classical record; the simulated pure trajectory still collapses to the sampled outcome.

MPS gates use the common C99 contraction and QR/SVD path. `factorization_device="cuda"` or an indexed CUDA device can offload local factorizations; XPU is optional. The tensors remain host resident. `max_memory_mb` limits workspace, `max_bond_dimension` limits virtual rank, and `max_discarded_weight` controls each split. A rank cap that cannot meet the requested per-split tolerance raises a resource error. The sum of discarded weights is a trajectory diagnostic, not a certified global fidelity bound. Streamed and dense batches need not consume random numbers in the same order.

`QuantumEquilibriumPropTrainer.build_mpo` exposes the local Hamiltonian without dense expansion. Its zero-temperature MPS route is variational: `dmrg_sweeps`, `dmrg_tolerance`, `dmrg_cutoff` and `max_bond_dimension` control the solve. The result exposes the maximum residual norm across its equilibrium preparations; `max_equilibrium_residual` can reject inadmissible solutions. A small residual indicates an approximate eigenstate, not proof of a global ground state, and finite-difference gradients remain sensitive to the nudge strength. Symmetric QEP counts three preparations (free, positive and negative nudge); nonsymmetric QEP reuses the free preparation and counts two. An exact positive-temperature Gibbs state is never silently replaced by a zero-temperature MPS.

The four-replica magic contraction rescales its transfer environment to preserve long-register moments. Its memory still grows as the eighth power of the largest MPS bond, so states with high entanglement may exceed the budget. Arbitrary graph-state preparation and monitored evolution also depend on actual bond ranks and topology. No fixed maximum number of qubits is imposed by these MPS interfaces.

LPDO states can be initialized directly from a pure `TensorTrainState` with `LPDOState.from_mps`. Local physical and purification ranks are independent: `chi_max` and `kappa_max` are optional caps, with memory admission and `max_discarded_weight` governing compression. Gates and channels use the same ordered wire convention, including nonadjacent ordered wire sets; channels must satisfy the trace-preserving condition. The LPDO is normalized after compression, and its cumulative and maximum per-split discarded weights are reported separately. These are purification diagnostics, not global mixed-state error certificates. Failed updates leave the previous state intact. Only the requested subsystem is expanded by `reduced_density_matrix`.

The reservoir accepts `backend="auto"`, `"dense"` or `"mps"`. Its MPS evolution groups commuting local Ising terms and applies a symmetric product formula without constructing the full Hamiltonian or unitary. `max_trotter_error` determines the step count from a conservative operator error bound; an explicit `trotter_steps` overrides that selection. `trotter_error_bound` describes the unitary product-formula error separately from `last_discarded_weight` for MPS splits. The readout uses memory-admitted primal or dual ridge regression with an unpenalized intercept. Explicit dense execution is still available when its matrices fit.

## Mixed-state geometry

`compute_sld_qfim_and_uhlmann` retains positive eigenvalues by default and reports the local SLD quantum Fisher matrix and Bures metric (one quarter of the QFIM). A caller may explicitly truncate small eigenvalue sums using `eig_tol`; a nonzero tangent in a truly null spectral block has no finite SLD metric. `bures_metric_norm` uses the same convention. The trace-normalized `bures_wasserstein_geodesic` uses aligned purification factors, including rank-deficient endpoints, and reports both local speed and endpoint Bures chord distance together with the path length (Bures angle). Local metric information alone does not determine the separation of endpoints along an arbitrary noisy trajectory.


For a physical operator expressed as a tensor-train MPO, both
`TensorTrainState.operator_moments` and `LPDOState.operator_moments` return
the normalized expectation and the squared norm of the centered operator.
The contraction streams local physical cores and reduced QR factors, with
no globally applied MPO or squared operator retained. For Hermitian
generators, `QuantumMetrologyHeisenbergEngine.pure_qfi` computes four times
the variance on an MPS; `mixed_qfi_upper_bound` returns the corresponding
upper bound on mixed-state SLD QFI, not the exact SLD metric. These methods
describe the represented state, including any preceding truncation.
MPS QR can use the configured CUDA or XPU factorization path, while the
contraction remains host-resident. The LPDO path inherits its state's
factorization device.

`TensorTrainOperator.from_pauli_sum` retains sparse term supports and
constructs a finite-state MPO when its active spans require less storage
than the direct sum. A sum of single-site terms has bond dimension at
most two. Longer-range terms increase the active span count; overlapping
terms can still require large bonds. Separate coefficient-scale buckets
are retained, and both the construction and combined MPO are admitted
against the memory budget.

The Dicke-space metrology engine uses diagonal and ladder-vector actions
for the collective spin operators, binomial amplitude recurrence for the
coherent spin state, and a two-dimensional GHZ dephasing/parity calculation.
It requires linear rather than quadratic storage in the number of spins.
The default twisting grid follows the decreasing OAT scale as the spin
count grows; supply `twist_angles` to select a specific grid. The explicit
matrix properties `Jx`, `Jy`, and `Jz` remain available on demand when
their allocation fits the budget.

### Momentum-resolved QFI and quantum-state weights

`momentum_qfi_spectrum` computes local-generator QFI on an MPS using a
bond-two Fourier MPO and the existing streamed centered-moment contraction.
It accepts a broadcast Hermitian generator or one local matrix per site,
including different site dimensions. Choose integer Fourier modes in
`range(n_sites)` to avoid unnecessary contractions. Opposite modes share
a contraction; evaluating the entire spectrum still requires work quadratic
in the site count at fixed tensor ranks.

```python
def inspect_weights(model, generators, modes, k, *, max_memory_mb=None):
    results = {}
    for weight in model.weight_states:
        spectrum = weight.momentum_qfi_spectrum(
            generators, modes=modes, max_memory_mb=max_memory_mb
        )
        results[weight.label] = spectrum.k_producible_bound(k)
    return results
```

This also works on the pure quantum-state weights of the sequence and
transduction models through their individual `weight_state` properties.
The bound is on fidelity to mixtures of states that factor over blocks of
at most `k` sites, using the discrete Fourier basis and the maximum local
generator spectral width (arXiv:2612.40099). It is not a fidelity bound for
an arbitrary MPS of bond dimension `k`, nor does it account for shot noise
or errors from earlier truncations.

For mixed states, `SLDGeometryResult.local_momentum_spectrum` reuses an
existing exact SLD-QFIM when coordinate j is the derivative generated
by the Hermitian observable on ordered site j. It requires the maximum
local spectral width. A generic parameter QFIM or LPDO purification
variance must not be substituted for these local unitary coordinates.

### Dephasing covariance of local channels

`QuantumChannelProgram.audit_dephasing_covariance()` checks each stage
in its declared computational basis, separating conversion of coherence
to populations from conversion of populations to coherence. The two
residuals are Frobenius norms of complementary blocks of the local
superoperator, evaluated from the Kraus operators without storing a
global Choi matrix. Preparation, discard and dimension-changing stages
are supported. Individual stages may fail while their composition passes.
This diagnostic does not assert that a single unknown quantum weight can
be reused without loss, or that the channel preserves arbitrary compact
group symmetries (arXiv:2612.30114).

### Sampling the stabilizer Rényi entropy of an MPS

The exact `audit_quantum_magic` uses a four-replica transfer environment,
which can grow as the eighth power of bond dimension. For larger pure MPS
weights, `estimate_m2_mps(state, shots=..., seed=..., max_memory_mb=...)`
constructs a right-canonical Pauli-amplitude tensor train with squared
virtual bond dimensions. It independently samples Pauli words according
to their squared normalized expectations and estimates the normalized
fourth moment. The returned entropy and fixed-sample confidence interval
do not require a dense statevector or the four-replica environment.
The entropy estimate itself is not unbiased, and relative accuracy can
still require exponentially many draws for extensive magic. The interval
covers sampling uncertainty only, not floating-point or prior truncation
errors. Exact and approximate APIs remain distinct.

## Train on your own data

Use the installed CLI with your own paths, field names, memory dimension and iteration budget. The shell variables below represent values you supply. Run `python -m openqml quantumai train --help` to see the arguments.

```bash
python -m openqml quantumai train "$DATA" "$WEIGHTS" \
  --input "$SOURCE_FIELD" --target "$TARGET_FIELD" --task sequence \
  --memory-dim "$DIM" --iterations "$STEPS" --backend auto
python -m openqml quantumai predict "$WEIGHTS" --text "$QUERY"
```

Use a path ending in `.npz` for the weights. The training command prints the actual path, selected backend, record count and loss before and after training. It checks for an existing checkpoint before writing. To continue training, supply the checkpoint as `--resume` and select a destination for the updated weights. The task and memory dimension come from the checkpoint. New target symbols extend its measurement alphabet. Each call uses the rows you supply and starts a fresh optimizer. Include earlier examples in the new data if their likelihood should still contribute to the objective.

```bash
python -m openqml quantumai train "$NEXT_DATA" "$NEXT_WEIGHTS" \
  --resume "$WEIGHTS" --input "$SOURCE_FIELD" --target "$TARGET_FIELD" \
  --iterations "$STEPS" --batch-size "$ROWS" --backend auto
```

For a sequence model, `predict --output-steps` changes the measured length for that query.

| Input | How to select observations |
| --- | --- |
| UTF-8 CSV | Use a unique header for each field. Use `--input` for one text column or `--features` followed by one or more numeric column names in feature order. |
| UTF-8 JSONL or NDJSON | Provide one object per line. Select a text or real vector field and its target by name. |
| NPZ | Select numeric or Unicode arrays with equal row counts. Loading never enables pickle. |
| Python | Pass an iterable of mappings to `fit_records`, or paired iterables of observations and targets to `fit`. |

```python
from openqml import QuantumChannelLearner


def fit_numeric(rows, columns, label, *, dim, iterations, path, query, backend="auto"):
    model = QuantumChannelLearner(dim, task="classification", backend=backend)
    report = model.fit_records(rows, features=columns, target=label, iterations=iterations)
    saved = model.save_quantum_weights(path)
    restored = QuantumChannelLearner.load_quantum_weights(saved, backend=backend)
    return report, restored.predict_proba(query)
```

For classification, provide string or integer labels. The model stores class names as strings. For sequence tasks, provide Unicode target strings. A later call to `fit` can extend the set of output symbols. Use `condition(query)` for the whole register, `generate(query, seed=seed)` for a single Born sample and `probability(query, target)` for an exact outcome probability. The readout length comes from the longest training target. Pass `output_steps` to change the number of measured sites, using the same length when comparing probabilities. The first blank ends the decoded string. Later registers are marginalized.

Text enters as UTF-8 computational basis bits. Numeric elements control phase rotations with angle `2 atan(x)`. The memory evolves under a learned unitary and a diagonal rotation for every input position. A second isometry writes all output sites before measurement. Each class effect is the product of a Kraus operator with its adjoint. The training objective is the mean negative log probability of the supplied targets. It uses analytic derivatives through both polar factors. The checkpoint stores the two normalized state tensors, target alphabet or class names, input kind and register length. It stores no training rows.

The memory dimension governs model capacity. Increasing it increases matrix storage quadratically. By default, training encodes each record once and keeps the paths available for repeated optimization. Set `max_memory_mb` or `--memory-mb` to limit estimated workspace. The budget does not include all runtime or allocator overhead.

### Reading large datasets

Set `batch_size` in Python or `--batch-size` in the CLI to limit how many records are contracted at once. The first pass determines the full set of labels and the longest target. Each optimizer evaluation rereads the data and sums the loss and gradient over all batches before updating either state. Smaller batches reduce workspace at the cost of more file reads and kernel launches. CSV, JSONL and NDJSON rows are read incrementally. NPZ loading still materializes the selected arrays.

For Python streams, pass a callable that opens a fresh iterator for each pass. All passes must supply the same records in the same order. A changing dataset aborts the fit before replacing the weights. A single-use iterator works with the default in-memory fit.

```python
def continue_training(path, read_rows, features, target, rows, iterations, destination):
    model = QuantumChannelLearner.load_quantum_weights(path)
    report = model.fit_records(
        read_rows, features=features, target=target, iterations=iterations, batch_size=rows
    )
    return report, model.save_quantum_weights(destination)
```

### CPU and CUDA execution

The CPU path uses OpenQML's compiled transfer sweep where available, with NumPy for other shapes and source builds without a compiler. `backend="auto"` selects CUDA when PyTorch, Triton and an NVIDIA device with compute capability 8.0 or later are available. It checks the current device first, then other visible compatible devices. On Linux x86-64, install `openqml[gpu]` with a CUDA-enabled PyTorch build. `backend="cuda"` requires that path on the current device; `backend="cuda:1"` selects a specific visible GPU. Transfer launches use the selected device context without changing the caller’s current GPU. `report.backend` identifies the training backend.

The CUDA path groups examples by path length. OpenQML's Triton kernels contract the indexed complex matrices, accumulate gradients of shared amplitudes and compute class probabilities. SciPy optimization, polar decompositions and output MPS factorization run on the CPU. The position-aligned `QuantumStateTransducer` also accepts `backend="cuda"` or an indexed CUDA device in `fit` when `trace_preserving=True`. Its early output sites only depend on earlier input positions. Choose `QuantumChannelLearner` for targets that require the entire observation.

### Custom quantum process learning

Use `QuantumChannelProgram` for a process whose structure you supply. Each
`QuantumChannelStep` consumes named registers and emits named registers with
explicit dimensions. Its local Kraus matrices can change dimension, introduce
a fresh register, discard a subsystem, or act on several registers jointly.
Live registers that are not selected are retained.

```python
from openqml import QuantumChannelProgram


def learn_process(registers, steps, pairs, *, trainable, iterations, memory_mb=None):
    program = QuantumChannelProgram(registers, steps, max_memory_mb=memory_mb)
    return program.fit_records(
        pairs, trainable_steps=trainable, iterations=iterations, backend="auto"
    )
```

Supply a callable returning the same paired input and target quantum states
on every pass. States may be normalized vectors or density matrices. Select
independent trainable stages by index, or map indices to shared labels to
tie stages initialized with the same Kraus isometry. Other stages remain
fixed. Training minimizes the mean half-squared Hilbert–Schmidt distance
through local contractions, with trace preservation enforced by isometric
updates. The returned program is independent of the original. Its
`weight_state(step)` is the normalized Choi purification of the local weights.
Use `evolve` to evaluate a new state and `pullback` to propagate an output
observable through the learned network.

The dense fit uses exact density matrices for the live registers. The memory
budget controls batch size and whether intermediate states are retained or
recomputed. It does not introduce a fixed register-count or channel-depth
limit. Optimization is local, and sharing numerical isometry parameters does
not imply the ability to reuse an unknown physical quantum state without
disturbance.

For width-preserving local qubit stages, pass a qubit `TensorTrainState`
or `LPDOState` to `evolve` (or use `evolve_lpdo` to specify memory, rank,
truncation and factorization-device options). Named register changes are mapped
to sites; the returned LPDO follows the declared output order. Multiwire
stages contract only the affected block, route nonadjacent wires through
SWAPs, and split the block back into canonical purification tensors.
Memory and optional rank limits determine the admissible local arity; a
dense local Kraus operator still has exponential storage in its own arity.
Dimension-changing stages and non-qubit registers still use the dense
process interface.

`fit_local_records` accepts structured input states and normalized targets on
a named output subsystem. It contracts only that reduced density matrix and
trains the selected local Stinespring isometries with projector parameter shifts.
Each tied occurrence contributes separately. Local unitary updates preserve CPTP
constraints. The number of shifts scales with the square of the local
Stinespring row count; this is not a constant-cost gradient algorithm for large
Kraus ranks. The gradient is exact for untruncated contractions up to numerical
precision, and approximate when LPDO compression discards weight. The report
includes the largest cumulative discarded weight over all evaluations, along
with the forward evaluation count. The local objective does not constrain
unmeasured global correlations.

```python
def fit_local_channel(program, pairs, output_names, trainable, iterations, memory_mb, input_state):
    trained, report = program.fit_local_records(
        pairs,
        readout_registers=output_names,
        trainable_steps=trainable,
        iterations=iterations,
        max_memory_mb=memory_mb,
    )
    state = trained.evolve_lpdo(input_state, max_memory_mb=memory_mb)
    return trained, report, state
```

For full-register supervision, use `fit_state_records` or
`fit_records(backend="lpdo")` with MPS/LPDO input-target pairs. Targets
follow the declared output register order. The objective is half the squared
Hilbert–Schmidt norm of the complete density-operator difference; it can
distinguish global correlations that local reduced states do not identify.
The same local Stinespring shifts differentiate the global overlap objective.
Each shifted state is contracted and released before the next. No dense
residual is formed. This objective can become insensitive for highly mixed
large-register states with very small purity, and near identical states
floating-point cancellation limits resolution. The report distinguishes
`global_state` and `local_state` objective scopes.

Two LPDOs of equal width also support `hilbert_schmidt_overlap`, `purity`,
and `bures_distance_bounds` using local density transfer contractions.
The latter brackets the Bures chord distance using the Hilbert–Schmidt
fidelity lower bound and superfidelity upper bound. The interval can be
loose for mixed states and is not an exact global Uhlmann fidelity solver.
When a state is pure, both fidelity bounds coincide. Rank-dependent memory
admission applies to these contractions; reported bounds concern the
represented states and exclude compression error.

### Memory recovery and retrodiction

Call `model.audit_recovery(query, reference=prior)` on a trained channel. Supply the prior as a normalized ket or a density matrix in the same memory space. The model encodes the query, traces out the first output and uses the learned instrument to measure the remaining memory. The resulting `born_probs` describe a second site. Use `predict_proba` for the first-site class distribution.

For a separate channel, supply its Kraus matrices and the output POVM. A channel may change dimension. The input and reference states share an input space, and the effects act on the output space.

```python
from openqml.quantumai import PetzBayesianRetrodictionEngine


def recover(query_state, prior, kraus, effects):
    return PetzBayesianRetrodictionEngine().run_petz_retrodiction_audit(
        state=query_state, reference=prior, kraus=kraus, effects=effects
    )
```

The result includes `recovered_state`, its `bures_distance` from the query, and the posterior state for each outcome under the prior. A zero-probability outcome has no posterior. The fidelity gain is only defined for equal input and output dimensions. Recovery quality depends on the channel and the prior.

### Complete measurement registers

Krylov and scar studies return `born_probs` in basis order. Coherent fusion uses the widest register, embedding shorter paths with zero amplitude at unused indices. No probability mass is discarded by ranking outcomes.

`QuantumChaosKrylovEngine` takes a spin, a normalized `initial_state`, `times`, two `kicks` and two field triples named `integrable_fields` and `chaotic_fields`. Each triple contains the ZZ coupling and the X and Z fields. The initial state determines the number of Ising sites. `QuantumScarMemoryEngine` takes a chain length, `revival_window`, `entropy_times`, `energy_window` and `overlap_cutoff`. Pass these engines as `chaos` and `scar`, together with a Petz result as `recovery`, when building `PureQuantumOmegaOrganism`.

## Usage

Supply observations and labels from your own training set. Prototype training requires the Born exponent, encoding depth, learning rate, repulsion scale, epoch count and decay factor. An explicit seed fixes the stream. Omit it to draw a fresh stream. Save a trained model with `model.save_quantum_weights(path)` and restore it with the same class's `load_quantum_weights(path)` method.


The angular encoder maps finite coordinates through arctangent and sizes token rotations from UTF-8 length. Prototype and joint-sequence checkpoints made with the earlier encoder require retraining. The shared transducer uses a separate checkpoint format.

### Prototype classification (`NativeQuantumStateAI`)

`NativeQuantumStateAI` encodes text or continuous vectors into normalized `n`-qubit Matrix Product States (MPS) and stores all trainable weights directly as normalized MPS quantum states. Inference runs in a single interference pass with Born-rule readout, and checkpoints store only the quantum weights and config. The checkpoint tensors are known numerical descriptions, so a model can evaluate their contractions repeatedly. This is distinct from repeatedly using a single unknown physical quantum state as a weight resource; simulations do not imply that such a state can be copied or reused without disturbance.

```python
import openqml as oq


def train_prototypes(
    inputs,
    labels,
    query,
    *,
    qubits,
    layers,
    order,
    epochs,
    lr,
    repulsion,
    decay,
    seed=None,
    memory_mb=None,
):
    config = oq.NativeQuantumAIConfig(
        num_qubits=qubits,
        encoding_layers=layers,
        born_order=order,
        max_memory_mb=memory_mb,
    )
    model = oq.NativeQuantumStateAI(config)
    report = model.fit(
        inputs,
        labels,
        epochs=epochs,
        learning_rate=lr,
        repulsion_scale=repulsion,
        lr_decay=decay,
        seed=seed,
    )
    return model, report, model.ask(query)
```

### Using simulator states

`model.encode_mps(item)` prepares a `sim.TensorTrainState` directly from an input, including the encoding's cumulative trace-distance bound from bond truncation. A learned `QuantumWeightState` or a conditional `QuantumSequenceOutput` can be copied into the same representation using `.to_mps()`. For a conditional channel this contains the full purification, including any retained memory and controls.

The same state can be measured or passed to sparse open-system evolution:

```python
from openqml.sim import PauliLindbladPlan


def noisy_readout(model, item, hamiltonian, observable, rates, time, shots, seed=None):
    state = model.encode_mps(item)
    bits = state.sample(shots=shots, seed=seed)
    plan = PauliLindbladPlan(hamiltonian, rates)
    estimate = plan.estimate(observable, time, initial_mps=state, samples=shots, seed=seed)
    sensitivity = plan.value_and_jvp(observable, time, initial_mps=state, time_tangent=1.0)
    return bits, estimate, sensitivity
```

The Lindblad plan contracts the initial Pauli moments over the MPS and reuses shared identity environments. Compiled trajectories and sparse sensitivities use the Rust orbit engine when available, without constructing a dense statevector or density matrix. The sensitivity above is with respect to evolution time, not the AI encoder parameters.

### Whole-register sequence readout (`QuantumStateSequenceAI`)

`QuantumStateSequenceAI` learns a single joint MPS across an input register and an output register. Conditioning on an encoded query projects onto the output register, and a single measurement produces a complete framed UTF-8 string with no autoregressive token loop.

```python
import openqml as oq


def train_sequence(inputs, targets, query, *, encoder, epochs, lr, seed=None):
    model = oq.QuantumStateSequenceAI(oq.QuantumSequenceConfig(input=encoder))
    report = model.fit(inputs, targets, epochs=epochs, learning_rate=lr, seed=seed)
    return model, report, model.generate(query, seed=seed)
```

The sequence model, transducer and sequence-mode channel learner support `.sample(query, shots=shots, seed=seed)` for independent measurements of one conditional state. Their shared simulator sampler uses a zero-dependency Rust CPU kernel by default when available and groups matching measurement prefixes. Set `backend="numpy"` to use the reference path, or `backend="rust"` to require the native kernel. The default `workers=0` selects threads from available CPUs and the admitted workload; `workers=1` selects one worker. Sampling stays within the memory budget and preserves the measurement order and random stream for a fixed seed (up to floating-point rounding).

Pass a `NativeQuantumAIConfig` as `encoder`. Leaving `output_qubits` unset lets the output register grow automatically to fit the longest training target. Checkpoints store only the complex site tensors and configuration.

### String transduction (`QuantumStateTransducer`)

`QuantumStateTransducer` learns variable-length string transformations from one shared four-register quantum state across all sequence positions, without attention or autoregressive feedback.

- **Projected mode** (default): Contracts adjacent virtual bonds with Bell projections and optimizes the negative log probability of complete target strings with SciPy L-BFGS. Pass `joint=True` to include projection success in the objective.
- **Trace-preserving mode** (`trace_preserving=True`): Evolves a causal quantum memory channel without postselection, enforcing completeness at every step via row polar decomposition.

```python
from openqml import QuantumStateTransducer, QuantumTransducerConfig


def train_channel(inputs, targets, query, *, bond_dim, iterations, seed=None):
    model = QuantumStateTransducer(
        QuantumTransducerConfig(bond_dim=bond_dim, trace_preserving=True, seed=seed)
    )
    report = model.fit(inputs, targets, iterations=iterations)
    return model, report, model.generate(query, seed=seed)
```

The channel retains terminal memory. Use `output = model.condition(query)` and `output.output_wires` to select the answer bits for a reduced density matrix or joint measurement.

To tie equivalent amplitudes across interchangeable characters, pass `exchangeable_symbols` and `symbol_slots` in the config. Both modes save pickle-free checkpoints and work with the [UTF-8 JSONL CLI example](../examples/state_transducer.py):

```bash
python examples/state_transducer.py train "$DATA" state.npz --bond-dim "$D" --iterations "$STEPS" --trace-preserving
python examples/state_transducer.py measure state.npz "$QUERY"
```

### Document and vector retrieval (`FullQuantumAI`)

`FullQuantumAI` (imported from `openqml.quantumai`) retrieves the highest-ranked document or vector from entries supplied to `ingest` or `ingest_vectors` using complex MPS overlaps. Set `num_qubits`, `gibbs_beta` and `p_body` in `FullQuantumAIConfig`. Training takes explicit `epochs`, `learning_rate` and `perturbation`. Supply the vector task when ingesting vectors. Vector updates evaluate every row, and `ask` returns all supporting documents unless you request `top_k`. Pass `gqsvt_coeffs` to enable spectral filtering, or set `observable_fraction` to mix Pauli measurement correlations into the score.

### State classification and noisy channel readout

`QuantumStateClassifier` fits one regularized Bures-Wasserstein barycenter per class and classifies new inputs by nearest Bures distance. Pass a parameterized circuit, normalized statevectors, or density matrices:

```python
import openqml as oq


def classify_states(circuit, wires, bindings, labels, queries):
    model = oq.QuantumStateClassifier(circuit, wires=wires).fit(bindings, labels)
    return model, model.predict(queries)
```

When outputs pass through a noisy channel, `QuantumChannelReadout` builds the Petz recovery map for the composed channel, pulls the classifier's square-root POVM back once, and evaluates calibrated Born probabilities directly on each input:

```python
from openqml.quantumai import QuantumChannelReadout, QuantumStateClassifier


def calibrated_measurement(model, queries, labels, wires, unitaries, kraus, query, budget_mb):
    states = [model.condition(x).reduced_density(wires) for x in queries]
    classifier = QuantumStateClassifier(max_memory_mb=budget_mb).fit(states, labels)
    readout = QuantumChannelReadout(classifier, unitaries=unitaries, kraus=kraus)
    output = model.condition(query)
    return readout.classes_, readout.measure(output, wires=wires)
```

Use `evolve` and `recover` to inspect intermediate density matrices, and `effects` or `compiled_effects` to inspect the original and pulled-back POVMs.

### Closed-loop studies and error-correcting codes

`QuantumOmegaClosedLoop` ([source](../src/openqml/quantumai/quantum_omega_closedloop.py)) bundles four closed-loop studies runnable from Python or via [examples/demo_quantum_omega_closedloop.py](../examples/demo_quantum_omega_closedloop.py):

| Study | Focus |
| --- | --- |
| `petz_kl` | Rotated polar-projected Petz recovery on supplied channels and a code isometry |
| `qcl_su8` | Sequential continual learning on a three-qubit `SU(8)` model using SLD-QFIM spectral projection and replay |
| `ssl_active` | Unlabeled Hilbert-Schmidt subspace transfer with Bures barycenters and QFIM / Holevo active queries |
| `qam_oov` | Associative memory basin denoising and ordered `SU(d)` subword readout |

```python
from openqml.quantumai import QAMReadout, QuantumOmegaClosedLoop, TextStudyData


def evaluate(training, evaluation, order_pairs, noise, seed, recovery, continual, transfer):
    data = TextStudyData(training, evaluation, order_pairs)
    return QuantumOmegaClosedLoop().run_full_closedloop_benchmark(
        data,
        seed=seed,
        readout=QAMReadout(**noise),
        recovery=recovery,
        continual=continual,
        transfer=transfer,
    )
```

Supply three independent inputs from `openqml.quantumai`. Each standalone engine accepts the corresponding object in `run`.

- `RecoveryStudy` takes a prior, Kraus operators, normalized validation statevectors, a code isometry, a second channel for the code and an optimization schedule. Use `build_bosonic_photon_loss` if the experiment models photon loss.
- `ContinualStudy` takes a sequence of training and evaluation splits, initial angles and learning settings. Each split contains training vectors, training labels, evaluation vectors and evaluation labels. The SU(8) engine uses eight amplitudes per row and binary labels.
- `TransferStudy` takes paired density matrices, labeled transfer splits, an active query pool, evaluation states, a Hermitian probe, starting indices and query settings. Both selection methods use the same budget. A query count of `query_budget + 1` indicates that the target accuracy was never reached.

For the CLI, pass the text records and readout settings in JSON. Give `--states` a pickle-free NPZ with keys matching the three study objects' field names. Store `tasks` as `task_count` and four arrays per zero-based index `i` named `task_{i}_train`, `task_{i}_labels`, `task_{i}_test` and `task_{i}_targets`. Each task may have a different row count.

To build a custom holographic erasure code from commuting Pauli generators or an explicit isometry matrix:

```python
from openqml.quantumai import HolographicIsometryCode, build_stabilizer_isometry


def reduced_state(generators, logical_state, region, memory_mb):
    matrix = build_stabilizer_isometry(generators, max_memory_mb=memory_mb)
    code = HolographicIsometryCode(matrix, local_dim=2, max_memory_mb=memory_mb)
    return code.boundary_erasure_channel(logical_state, region)
```

### Exporting to OpenQML circuits

Encoders and study channels export directly to standard `openqml.Circuit` objects for simulation, compilation, or conversion to external SDKs:

```python
import openqml as oq


def export_encoding(texts, character, position, config, seed=None):
    vocab = oq.CharacterQuantumVocabulary().fit_texts(texts)
    encoder = oq.CharacterQuantumEncoder(vocab, config, seed=seed)
    (token,) = vocab.encode_chars(character)
    return encoder.to_circuit(token, position=position)
```

For trainable rotation layers (`RZ-RY-RZ` plus CNOT rings), use `export_to_openqml_circuit` or `hardware_efficient_layer_spec` with `LayerCheckpoint`. See [interoperability.md](interoperability.md#quantum-ai-circuit-export) for SDK export and [hybrid-training.md](hybrid-training.md) for PyTorch, JAX, and Flax integration.

`encode_token` and `encode_text` keep circuit snapshots. Access
`state.statevector` or `state.density_matrix` to materialize and cache a dense
view within the configured budget. Use `state.expectations(...)` to read
observables through the execution planner. QRAC also exposes a pure state.
Amplitude gate export retains complex phases, and the reuploading map uses
all token ID bits while preserving the mapping as new characters are added.
`QuantumPositionalEncoder` accepts leading batch dimensions on statevectors
and density matrices. Its optional `max_memory_mb` controls dense positional
operations, including explicit unitary materialization.

## Backends and Memory Limits

| Backend | Behavior |
| --- | --- |
| `auto` | Uses the compiled OpenQML C99 CPU extension when installed, otherwise NumPy |
| `cpu` | Requires the compiled C99 extension |
| `numpy` | Forces the portable NumPy implementation |
| `cuda` | Runs batched complex kernels on NVIDIA GPUs (requires `openqml[gpu]`, Triton 3.4+, compute capability 8.0+) |

- **GPU offload**: Pass `backend="cuda"` to study engines, or set `factorization_device="cuda"` (or an indexed device such as `"cuda:1"`) on MPS models to offload large local QR/SVD factorizations to PyTorch while keeping the MPS on host memory. Local factorization can also use an available PyTorch XPU provider. It checks the selected device and memory, and retains CPU factorization when the operation is too small or cannot fit. This does not distribute the MPS itself.
- **Memory guards**: Set `max_memory_mb` on any model config to enforce explicit admission limits. Dense full-state routines (`O(2^n)` statevectors and `O(4^n)` density matrices) raise `MemoryBudgetExceededError` before exhausting RAM.
- **Bond rank**: Leaving `max_bond_dim=None` lets MPS bond rank grow within the memory budget; setting an integer caps bond rank rather than qubit count.

See [compute.md](compute.md#dense-quantum-ai-kernels) for C99 and Triton kernel details.

## Technical Reading

- Stoudenmire and Schwab, [Supervised Learning with Tensor Networks](https://arxiv.org/abs/1605.05775) (2016)
- Han et al., [Unsupervised Generative Modeling Using Matrix Product States](https://doi.org/10.1103/PhysRevX.8.031012) (2018)
- Knill and Laflamme, [A Theory of Quantum Error-Correcting Codes](https://arxiv.org/abs/quant-ph/9604034) (1997)
- Junge et al., [Universal Recovery Maps and Approximate Sufficiency of Quantum Relative Entropy](https://doi.org/10.1007/s00023-018-0716-0) (2018)
- Stokes et al., [Quantum Natural Gradient](https://quantum-journal.org/papers/q-2020-05-25-269/) (2020)
- Bhatia, Jain, and Lim, [On the Bures-Wasserstein Distance Between Positive Definite Matrices](https://doi.org/10.1016/j.exmath.2018.01.002) (2019)
- Ding et al., [Quantum Active Learning](https://arxiv.org/abs/2405.18230) (2024)
- Chen and Zhang, [Intrinsic Preservation of Plasticity in Continual Quantum Learning](https://arxiv.org/abs/2511.17228) (2025)

### Floquet modes and state distances

`openqml.quantumai.floquet_modes(propagator, period)` returns quasienergies
and orthonormal Schur modes for a unitary propagator, including at degenerate
quasienergies. In `FloquetDTCConfig`, supply `local_fields` for measured or
designed fields and `disorder_scale` to explicitly sample a disorder
realization. The default adds no random local field. Embeddings exceeding a
sector's carrier capacity are rejected before encoding.

`bures_wasserstein_sq` computes the squared distance by aligning positive
matrix factors. In particular, identical density matrices have zero distance
even when rank deficient. Both changes address numerical cases also discussed
in the [QuTiP 5.4 release notes](https://github.com/qutip/qutip/releases/tag/v5.4.0).

### Quantum graph inference and binary MERA

`run_loopy_quantum_bp` takes a simple undirected graph, one Hermitian two-dimensional Hamiltonian per node and one four-dimensional Hamiltonian per edge. The edge matrix follows the supplied endpoint order. By default it includes exact Gibbs diagnostics; pass `exact_diagnostics=False` to run only local message passing and avoid creating a full-system density matrix. Exact free energy and marginal-error diagnostics are then `None`. Use `max_memory_mb` to bound the workspace.

`HolographicHyperbolicMERA` accepts one pair of isometry angles per layer and one swap angle between successive layers. A hierarchy of depth `d` has `2**d` leaves. Its isometry is built by local tensor contractions, and pairwise information metrics use pure-state reductions rather than full density matrices. The statevector still grows exponentially with the number of leaves; the memory policy rejects configurations that exceed the admitted workspace.

### Dense channel device selection

The dense complex128 channel engine tries CUDA first in auto mode, then other available PyTorch accelerators that pass the same memory and precision checks. It accepts explicit PyTorch accelerator
device identifiers, including a device index. It checks the actual registered
device, queries its available memory, and checks complex128 matrix arithmetic
before execution. Vendor-specific Triton optimizations are used only when the
CUDA capability checks pass; other admitted devices use tensor operations.
Explicit accelerator requests do not silently substitute CPU execution. This
path does not imply support on devices without complex128 or a free-memory
query; these devices require a separate numerical or memory contract.


The truncated Kerr-cat engine accepts any Fock dimension that contains both
parity sectors and an excited level, subject to the memory budget.
`coherent_tail_bound(alpha)` bounds the omitted ideal reference-cat
probability; it does not bound detuned eigenvalue errors. Choose the cutoff
for the requested amplitude and accuracy. The cat eigenvectors are obtained
in separate even and odd parity sectors to avoid accidental mixing near
degeneracy.


### Coupled continuum registers

The Majorana braid acts on two logical wires and extends by identity to
additional wires. The continuum engines therefore accept power-of-two
logical dimensions of at least four, within the admitted memory budget.
When the spectral subspace and logical code have different dimensions,
supply the corresponding isometric embeddings. A Floquet readout into a
different output dimension requires an explicit column-stochastic map;
outcomes are not folded by modular indexing. The coupled Hamiltonian is
projected into the same logical basis used for the state. Local amplitude
damping and Petz recovery act on the entire admitted register.
`all_couplings_verified` reports numerical and structural consistency,
not an empirical performance or quantum-advantage threshold.

The collective-spin metrology engine admits any positive spin count
subject to memory, including odd counts. Optional `twist_angles` specify
the pulse sequence; the parity Fisher information is evaluated at the
deterministic-outcome boundary by continuity.

### Graph-state Born readout

A fitted `QuantumStateClassifier` can compile its measurement through a
`QuantumChannelReadout` as before. In addition to sequence outputs, the
measurement accepts a `PEPSState` or its converged `PEPSBPEnvironment`:

```python
import numpy as np
from openqml import Circuit, PEPSState
from openqml.quantumai import QuantumChannelReadout, QuantumStateClassifier

graph_state = PEPSState.rectangular(2, 2, [1, 0]).evolve(Circuit(4).h(0).cx(0, 3))
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
other = np.array([1, 0, 0, -1]) / np.sqrt(2)
classifier = QuantumStateClassifier(backend="numpy").fit(np.stack((bell, other)), [0, 1])
readout = QuantumChannelReadout(classifier, unitaries=[np.eye(4)], kraus=[np.eye(4)])
environment = graph_state.belief_propagation()
probabilities = readout.measure(environment, wires=[0, 3])
```

The selected sites must have a combined Hilbert-space dimension matching
the learned POVM. Their reduced density is computed from the graph
without constructing a full statevector or global density matrix.
The exact graph state is also accepted when the full contraction fits the
budget. On a loopy graph the BP-based probabilities approximate those of
the original state; convergence of local messages is not a global
accuracy certificate.
