# Quantum AI research

OpenQML simulates quantum states for supervised learning. Choose a shared
state for transformations across positions, a joint register for whole
sequences, or a set of prototypes for classification. Training starts with
caller-supplied examples. The package ships without a language corpus,
answers or trained checkpoints.

[Python API](api.md#quantum-ai-research-apis)

## Channels and joint measurement

OpenQML represents inputs and learned weights as statevectors or density
matrices. Ordered operators can fail to commute, so the simulator preserves
their order. A complete set of Kraus outcomes defines a completely positive,
trace-preserving (CPTP) channel. Conditioning on one outcome requires
normalization and can have a small success probability. The sequence models
share a quantum state across a whole mapping. They use neither attention
nor autoregressive token prediction.

For a conditional output, `reduced_density(wires)` traces out every other
site of the matrix product state (MPS). The first wire supplied is the most
significant bit. The returned matrix stores correlations and off-diagonal
coherences. Keeping $k$ wires requires $4^k$ matrix entries, even for an MPS
with small bonds. The memory check includes the bond environments.

`QuantumStateClassifier.fit` estimates regularized Bures barycenters
$\rho_c$ for the supplied classes. Their empirical proportions $p_c$ define
the reference state $\sigma=\sum_c p_c\rho_c$. The square-root measurement
uses effects $E_c=\sigma^{-1/2}p_c\rho_c\sigma^{-1/2}$ on its support.
Outside this support, the effects split the identity according to $p_c$.

`QuantumChannelReadout` takes ordered unitaries and noise Kraus operators.
For the composed channel $\mathcal N$ with Kraus operators $K_j$, its Petz
recovery has operators
$R_j=\sqrt{\sigma} K_j^\dagger \mathcal N(\sigma)^{-1/2}$.
Inverse powers act on the support. The complementary outcome prepares
$\sigma$, preserving trace for states outside that support. Recovery
returns the reference state from its image. Lossy channels can still erase
information about other inputs.

The simulator pulls the measurement back through recovery and evolution
once, then evaluates the Born rule for each input,

$$
P(c|x)=\mathrm{Tr}\left[\rho_x\,\mathcal N^*
  \big(\mathcal R_\sigma^*(E_c)\big)\right].
$$

The following function takes a trained sequence model, labeled calibration
queries and a channel supplied by the caller. It measures the selected
output wires together. A refit of the classifier requires a new readout.

```python
from openqml.quantumai import QuantumChannelReadout, QuantumStateClassifier


def calibrated_measurement(model, queries, labels, wires, unitaries, kraus, query, budget_mb):
    states = [model.condition(x).reduced_density(wires) for x in queries]
    classifier = QuantumStateClassifier(max_memory_mb=budget_mb).fit(states, labels)
    readout = QuantumChannelReadout(classifier, unitaries=unitaries, kraus=kraus)
    output = model.condition(query)
    return readout.classes_, readout.measure(output, wires=wires)
```

`evolve` and `recover` expose the intermediate density matrices for inspection.
`effects` and `compiled_effects` give the original and pulled-back POVMs.
The C99 backend evaluates the real Hilbert–Schmidt product of Hermitian
matrices directly from interleaved buffers for small batches.

## Shared state transducer

`QuantumStateTransducer` uses one normalized complex state $W_{x,y,l,r}$
at each position. A Unicode symbol indexes a computational basis state.
The sparse encoding contracts that basis vector directly with $W$.
`condition_state` also accepts a normalized, possibly entangled input MPS.
Neither path uses attention or feeds measured output back into the model.

### Trace-preserving memory channel

Set `trace_preserving=True` to learn an ordered transformation without
postselection. For each input symbol $x$, the model applies an isometry
to a quantum memory and a fresh output register. It stores the isometries
as one normalized weight state. With $N$ input codes (including blank)
and memory dimension $D$, the Kraus matrices obey

$$
K_{x,y}=\sqrt{ND}\,W_{x,y,:,:}^{T}, \qquad
\sum_y K_{x,y}^\dagger K_{x,y}=I_D .
$$

The model uses a row polar decomposition to enforce completeness at
each optimizer evaluation. Its analytic derivative solves a Sylvester
equation. The CPU kernel contracts the joint amplitude path, rescales
at each step and propagates the adjoint from the full final memory.
A path of $t$ symbols takes $O(tD^2)$ arithmetic and $O(tD)$ gradient
storage after factoring the shared state. The NumPy path uses the same
objective when the extension is unavailable.

The memory starts in $|0\rangle$. The probability of an output string is
$\|K_{x_t,y_t}\cdots K_{x_1,y_1}|0\rangle\|^2$. The first blank terminates
the answer. If the answer is shorter than the register, the probability
includes that blank and sums over every later outcome. No measured symbol
is fed back. Both values of `joint` give the same probability because the
instrument has unit success probability. The probability of a particular
answer can still be small.

```python
from openqml.quantumai import QuantumStateTransducer, QuantumTransducerConfig


def train_channel(inputs, targets, query, memory_dim, iterations, budget_mb):
    config = QuantumTransducerConfig(
        bond_dim=memory_dim, trace_preserving=True, max_memory_mb=budget_mb
    )
    model = QuantumStateTransducer(config)
    report = model.fit(inputs, targets, iterations=iterations)
    output = model.condition(query)
    return model, report, output
```

`output.sites` purifies the answer together with the final memory.
`condition_state` additionally retains the coherent input controls after
each emitted register. Use `output.output_wires` to select answer bits
for a joint measurement. Tracing out the controls discards coherences
between distinct input strings. The channel rejects input states with
support on unassigned codes. For a basis input the simulator factors
each distinct symbol once per query.

This channel is causal in the input. An early output marginal cannot
depend on a later input. Use the projection path for transformations
that need such dependencies. Both modes save the normalized complex
state and alphabet in a pickle-free checkpoint.

### Projected shared state

The default configuration retains the projection model and can load
existing projection checkpoints.

For input $x$, let $A_i(y) = W_{x_i,y,:,:}$. Joining adjacent virtual
registers with normalized Bell bras and projecting the ends onto zero gives

$$
a_x(y)=D^{-(L-1)/2} e_0^T A_1(y_1)\cdots A_L(y_L)e_0,
\qquad P(y\mid x)=\frac{|a_x(y)|^2}{\sum_{z\text{ valid}} |a_x(z)|^2}.
$$

A blank code marks the start of padding. The model derives the alphabet
and the largest necessary output extension from the training pairs.
It can measure longer strings with the same state. A new input character
requires further training or inclusion in an explicit symmetry group.
A target longer than the query plus the learned extension has zero probability.

```python
from openqml import QuantumStateTransducer, QuantumTransducerConfig


def train_and_measure(inputs, targets, query, bond_dim, iterations, path):
    model = QuantumStateTransducer(QuantumTransducerConfig(bond_dim=bond_dim))
    report = model.fit(inputs, targets, iterations=iterations)
    checkpoint = model.save_quantum_weights(path)
    restored = QuantumStateTransducer.load_quantum_weights(checkpoint)
    return restored.generate(query), report.loss_history
```

The [command-line example](../examples/state_transducer.py) reads UTF-8
JSON Lines. Each record needs string fields `input` and `target`.
Supply the training file, bond dimension and optimization budget.
Append `--trace-preserving` to the training command for the channel model.

```bash
python examples/state_transducer.py train "$DATA" state.npz --bond-dim "$D" --iterations "$STEPS"
python examples/state_transducer.py measure state.npz "$QUERY"
```

The loss is the mean negative log probability of complete target strings.
Left and right density contractions sum over valid sequences without
listing them. SciPy L-BFGS uses the analytic gradient through the normalized
state. The checkpoint stores amplitudes, symbol encodings and configuration.
`weight_state` returns a detached qubit MPS. `fidelity` evaluates an exact
string probability and `sample` draws independent measurements. The reported
projection probability can be very small even for a confident conditional
prediction. These are simulated measurements.

By default, training maximizes the conditional probability of a target.
With `fit(inputs, targets, joint=True)` the objective includes the success
of the input and bond projections. For each pair the loss is
$-\log |a_x(y)|^2$. The same flag on `log_fidelity` and `fidelity` selects
that joint probability. The log form remains useful when the probability
underflows. `transfer_instrument(symbol, first=...)` gives the local Kraus
operators in the order blank, output alphabet, failure. Use `None` for a
padded input. Summing every outcome preserves trace. The joint event
excludes failure, invalid padding and a nonzero final boundary.

The CPU extension fuses rescaling, propagation and reverse differentiation.
For length $L$, bond dimension $D$ and output alphabet size $S$ including
padding, conditional training takes $O(LSD^3)$ arithmetic and stores
$O(LD^2)$ forward environments. The joint objective follows a single
amplitude path in $O(LD^2)$ arithmetic and stores $O(LD)$ amplitudes.
Scoring uses two rolling frames. Larger matrix products use NumPy and BLAS.
A source installation can run both losses without the extension.

With `exchangeable_symbols`, the caller declares a group of interchangeable
characters. Simultaneous relabeling of input, output and virtual registers
ties equivalent amplitudes during training. This is an explicit symmetry
assumption. It supplies no mapping between strings. For $K$ declared
characters and $s$ symbol slots the effective bond is
$D=\text{bond\_dim}(K+1)^s$. Without the group $D=\text{bond\_dim}$.
Local storage scales as input alphabet size times output alphabet size
times $D^2$, including each blank. Increasing the number of slots can
quickly exhaust the memory budget.

## Trainable quantum-state sequence model

`QuantumStateSequenceAI` learns a pure joint state $|W\rangle$ on an input
register and an independently sized output register. Its only learned
parameter is the set of complex MPS site tensors of $|W\rangle$. The
input encoder converts text or numerical vectors directly to $|x\rangle$;
there is no trained classical embedding. The encoder is a feature map,
not an injective representation of arbitrary inputs.

The unnormalized conditional output is
$|v_x\rangle=(\langle x|\otimes I)|W\rangle$. Its squared norm is the
success probability of that projection. After normalization, measuring
the output register gives a joint distribution over framed UTF-8
bitstrings. A simulator can sample that single joint distribution by
conditional measurements; it does not invoke an autoregressive model
or feed generated text back into the model.

Training uses the conditional fidelity
$F=|\langle y|v_x/\|v_x\|\rangle|^2$. A phase-aligned tangent update
moves the joint state toward the target output, then compresses the
result with QR/SVD and restores its unit norm. Checkpoints store the
complex amplitudes and the configuration, not the training answers.

```python
from openqml import (
    NativeQuantumAIConfig,
    QuantumSequenceConfig,
    QuantumStateSequenceAI,
)


def train_joint(inputs, targets, input_width, memory_mb, epochs, rate):
    config = QuantumSequenceConfig(
        input=NativeQuantumAIConfig(num_qubits=input_width, max_memory_mb=memory_mb)
    )
    model = QuantumStateSequenceAI(config)
    report = model.fit(inputs, targets, epochs=epochs, learning_rate=rate)
    return model, report
```

The output register uses nine bits per UTF-8 byte and one termination
bit. Omitting `output_qubits` lets it grow with the longest training target.
The model appends zero-state sites to preserve the old output frames.
An explicit width remains fixed. Invalid
measured frames raise a validation error. The model does not yet provide
general reasoning, unconstrained text generation, or a physically
prepared QPU state. Very low projection success probabilities also
make direct hardware postselection impractical.

**Resources and performance.** Both register widths accept positive
integers. `max_bond_dim=None` permits rank growth subject to the memory
policy; an explicit value caps MPS bond rank, not qubit count. Dense
states still require exponential storage and highly entangled MPS can
also grow exponentially. Memory admission estimates tensor and local
factorization storage rather than enforcing an operating-system RSS
limit. By default, the available-memory policy is used, unless
`max_memory_mb` is set. CPU kernels handle small bonds, while larger
contractions use BLAS and LAPACK; set `factorization_device="cuda"` to
offload sufficiently large local QR/SVD factorizations through the
shared Torch compute kernel (the MPS itself remains host-resident).
The default `openqml.sim.MPSBackend()` uses memory-derived limits rather than
fixed rank, operation-count or work-count ceilings. Callers may set explicit
limits for bounded execution.

`FullQuantumAIConfig` no longer silently subsamples input text or limits
the knowledge subspace to 64 entries. Its exact dense knowledge retrieval
requires quadratic workspace in the number of entries and raises a resource
error if that workspace does not fit. The vector path applies the diagonal
Gibbs operator directly, without constructing an identity or Gram matrix.
The standalone Magnus and Riemannian semantic learners accept a configurable
Hilbert dimension; their dense Lie basis and QFIM remain memory-intensive.

`NativeQuantumStateAI` fits normalized class prototypes and returns labels
and overlap scores. Its checkpoints contain no response field. An older
checkpoint's response metadata is ignored. `FullQuantumAI.ask` retrieves the
highest-ranked document from data supplied to `ingest`. It rejects an empty
collection. Supply `gqsvt_coeffs` explicitly to enable spectral filtering.
The default scoring path uses complex MPS overlaps. `observable_fraction`
can mix in correlations of Pauli measurements.

Related methods: Stoudenmire and Schwab,
[Supervised Learning with Tensor Networks](https://arxiv.org/abs/1605.05775)
(2016); Han et al.,
[Unsupervised Generative Modeling Using Matrix Product States](https://doi.org/10.1103/PhysRevX.8.031012)
(2018). The conditional state update above is OpenQML's implementation;
these papers describe the broader tensor-network learning approach.

## Architectural principles

The proposed research architecture separates four roles: state preparation,
state evolution, a learning rule, and measurement. These components share
quantum information objects rather than a conventional token-attention stack.
The available APIs do not yet form a general-purpose non-autoregressive
generative model.

**State preparation.** A pure input is represented by a normalized vector
$|\psi\rangle$; mixed-state inputs use a density operator
$\rho \succeq 0$, $\operatorname{Tr}\rho=1$. The character encoder prepares
states using trainable rotations and a position-dependent representation.
The subword study instead combines SU(4) transformations associated with
character groups in their input order. Multiplication order matters because
the transformations need not commute.

**Channels and recovery.** A completely positive trace-preserving (CPTP) map
$\mathcal N(\rho)=\sum_i K_i\rho K_i^\dagger$ models both reversible evolution
and information loss. For a reference state $\sigma$, the unrotated Petz map
has the form

$
\mathcal R_{\sigma,\mathcal N}(X)
=\sigma^{1/2}\,\mathcal N^\dagger\!\left(
\mathcal N(\sigma)^{-1/2}X\mathcal N(\sigma)^{-1/2}
\right)\sigma^{1/2},
$

with inverses understood on the supported subspace. The HQ-QID recovery study
also evaluates rotations and polar-projected recovery updates; the bosonic
study optimizes a truncated code isometry together with its recovery. The
Knill-Laflamme residual quantifies how close the modeled error operators are
to satisfying the code condition. Neither a recovery map nor the residual
implies that an arbitrary unknown state can be recovered from arbitrary noise.

**Learning and classification.** Fisher geometry quantifies how a state
changes when its model parameters change. In the continual-learning study,
an eigendecomposition of the accumulated SLD-QFIM identifies parameter
directions associated with changes to previously learned states. The
spectral attenuation and replay terms implement the update described below.
For transfer and classification, the squared Bures-Wasserstein distance
between trace-one density matrices is

$
d_{\mathrm{BW}}^2(\rho,\sigma)
=2-2\operatorname{Tr}\sqrt{\sqrt{\rho}\,\sigma\,\sqrt{\rho}}.
$

A Bures barycenter is a prototype minimizing the sum of these squared
distances to the training states of a class. The classifier evaluates the
distance to each prototype and chooses the nearest. Active-learning scores
consider information about the candidate state ensemble and its features.

**Measurement.** A positive operator-valued measure (POVM) consists of
positive operators $E_k$ that sum to the identity. The Born probability
$p_k=\operatorname{Tr}(E_k\rho)$ supplies an outcome distribution. The
measurement interface can return these probabilities directly. In the
associative-memory study, a channel acts before the readout; the reported
fidelity and classification accuracy describe the simulated task rather
than an established general memory capacity.

The implementation exposes these mechanisms separately so that new
state preparations, measurements and circuit exports can be investigated
without coupling every experiment to one complete model.

## Install and run

The standard installation includes SciPy and the CPU implementations.

```bash
python -m pip install -U openqml
```

Use `python -m openqml doctor --check-imports --report` to check the
installation. The
[HQ-QID example script](../examples/demo_quantum_omega_closedloop.py) can be
run from the root of a source checkout with a JSON file and `--seed`.

## Classify your own data

`QuantumStateClassifier` uses the Bures barycenter method from the HQ-QID
transfer study. Each class has one prototype. Prediction selects the closest
prototype, and `transform` returns the squared distances in `classes_` order.
The example below fits four labeled inputs and predicts two new ones.

```python
import openqml as oq

circuit = oq.Circuit(2).ry(oq.Parameter("theta"), 0).cx(0, 1)
model = oq.QuantumStateClassifier(circuit, wires=(1,))
model.fit([[0.0], [0.1], [3.0], [3.1]], ["low", "low", "high", "high"])
print(model.predict([[0.3], [2.9]]).tolist())  # ['low', 'high']
```

With a circuit, each row supplies one value per parameter in
`model.circuit.parameters` order. OpenQML converts supported external circuits
to its IR once. Without a circuit, pass an array of normalized statevectors
of shape `(samples, dimension)`, a batch of density matrices of shape
`(samples, dimension, dimension)`, or the results of `encoder.encode_text`.
Wrap a single density matrix in a list to keep the sample axis.

By default, the classifier uses the whole state. To read a small subsystem,
pass `wires` in the order you want, most significant first. The local planner
evaluates the Pauli terms needed to reconstruct that subsystem. For `k`
selected wires there are `4**k` terms. Cost also depends on the gates that
influence those wires. The memory budget applies to the modeled work arrays.

## HQ-QID closed-loop studies

`QuantumOmegaClosedLoop` combines three numerical studies with a text and
readout study. The three numerical studies generate states from the supplied
seed and keep the physical systems listed below. The text study takes your
labelled splits and noise parameters. To run it on its own, use
`engine.qam_oov.run(data, readout=readout, seed=seed)`.
[Source](../src/openqml/quantumai/quantum_omega_closedloop.py)

| Study | Model and task | Report fields to inspect |
| --- | --- | --- |
| Channel recovery (`petz_kl`) | Fit a rotated Petz map for a two-qubit channel with coherent drift, biased amplitude damping, and dephasing. The fit uses a fixed prior and projects the recovery operators with a polar decomposition. The photon-loss study alternates recovery and code-isometry updates in an 11-level Fock space. | `blind_polar_petz_fid` for mean fidelity on separately sampled input states, `bosonic_kl_after` for the Knill–Laflamme residual, and `bosonic_cptp_err` for trace preservation. |
| Continual learning (`qcl_su8`) | Train a three-qubit SU(8) model with 99 parameters on four binary tasks in sequence. The update uses a spectral projection of the symmetric logarithmic derivative quantum Fisher information matrix (SLD-QFIM) and replay anchored to earlier states and readouts. | `su8_hybrid_qfish_acc` for final mean accuracy and `su8_hybrid_qfish_bwt` for backward transfer. |
| Few-shot transfer and active learning (`ssl_active`) | Learn a subspace from unlabeled state pairs with a regularized Hilbert–Schmidt eigenproblem. Classify new states using Bures–Wasserstein distances to class barycenters with two labels per class. The separate active-learning study scores its pool using leverage, marginal Holevo information, and quantum Fisher information. | `ssl_ood_pretrained_acc` for transfer accuracy and `active_final_acc` for accuracy after five active queries in the simulated pool. |
| Associative memory and subword readout (`qam_oov`) | Reset the noise bit in each occupied basin. The subword encoder uses ordered SU(d) transformations, with d equal to the class count or two for a single class. Pure-state overlaps give the same nearest neighbours as Bures distance. | `qam_denoised_fid` and `qam_denoised_acc` for the readout study. `subword_oov_acc` measures held-out words, and `subword_order_dist` measures the Frobenius distance between two orderings. |

```python
from openqml.quantumai import QAMReadout, QuantumOmegaClosedLoop, TextStudyData


def evaluate(training, evaluation, order_pairs, noise, seed):
    data = TextStudyData(training, evaluation, order_pairs)
    return QuantumOmegaClosedLoop().run_full_closedloop_benchmark(
        data, seed=seed, readout=QAMReadout(**noise)
    )
```

The JSON file for `examples/demo_quantum_omega_closedloop.py` uses
`training` and `evaluation` arrays of text and integer-label pairs, plus
`order_pairs` containing two strings each. Labels start at zero.
Include a `readout` object with `p_flip`, `p_depolarize`, `readout_std`
and `trials_per_class`. The two probabilities must be in [0, 1]. Each trial
uses the same readout noise for both measurements. The register has one
noise bit and enough label bits to address the training classes. Extra
basis states pass through unchanged. The success projectors omit noise
and unused outcomes, so their probabilities can sum to less than one.

Use `report.to_dict()` for JSON output. To fit your own data with the same
backend, create the classifier with `engine.ssl_active.classifier(circuit, wires=(1,))`.

Accuracy fields are fractions. Backward transfer is the mean change in
earlier-task accuracy between learning each task and finishing the sequence.
A negative value indicates a drop. Report values describe the generated
states, tasks, and noise for the chosen seed.

### Optical and continual studies

A complex `code_isometry` with orthonormal columns specifies the physical
and logical spaces. For the optical switch, each row represents a Fock level
and each column a class. Supply `alpha`, `duration`, `kappa_dt`, `p_phi`,
`phase_angle`, a nonempty sequence of `(theta, phi)` pairs in `gqsp_angles`,
and `initial_phase`. Both suites use `TextStudyData` with `entailment_triples`.

- Construct `PureQuantumIntelligence` with an `UnbrokenBlindPetzOpticalChannel`.
  Pass the logical Kraus operators, memory and training parameters to
  `run_autonomous_intelligence_suite`. The operators must preserve trace.
- Construct `ApexAutonomousQuantumIntelligence` with a
  `SuperPetzCoTrainableOpticalPipeline` and a `LindbladDissipativeCoolingQAM`
  of matching dimension. Pass a `ContinualSchedule` for both training phases
  and a `ContextualProbe` with a state, projectors and expected intermediate
  states to `run_apex_suite`. Both optimizers see the same phase schedule.
- In both reports, `all_invariants_passed` checks numerical constraints such
  as trace preservation and probability normalization. Inspect accuracy,
  risk and recovery metrics separately for your data and channel.

`QuantumSingularityAutonomous` accepts a physical code matrix and physical
Kraus operators. Its logical dimension, signal degree, minimum recovery rank
and class count are independent. Specify the number of classes, lexical and
subword bucket counts, Magnus coefficient, basin size, damping probability
and seed. The rows of `gqsp_angles` are `(theta, phi, lambda)` triples. A
matrix of length L gives a degree L − 1 filter. During training, the adjoint
of the composed noise and recovery channel propagates the measurement
gradient to the input encoder.

For the combined benchmark supply normalized logical probes, the bosonic
evolution settings, `RelationStudyData` and a sequence of binary tasks.
Each task contains pairs of density matrices and labels. Provide at least
two tasks and a positive step count per task. For the contrastive study,
include at least three classes and two training examples per class.
Graph dimensions follow the edge data unless `relation_dim` overrides
the state dimension. Relational metrics now use the `relation_` prefix.

### Supply an error-correcting code

Pass your own encoding matrix or derive it from independent commuting
Pauli generators. Each word contains one symbol per site and can start
with a sign. The matrix columns span the simultaneous +1 eigenspace
of the signed operators. The holographic model infers site counts from
the matrix dimensions and the local dimension.

```python
from openqml.quantumai import HolographicIsometryCode, build_stabilizer_isometry


def reduced_state(generators, logical_state, region, memory_mb):
    matrix = build_stabilizer_isometry(generators, max_memory_mb=memory_mb)
    code = HolographicIsometryCode(matrix, local_dim=2, max_memory_mb=memory_mb)
    return code.boundary_erasure_channel(logical_state, region)
```

`HolographicIsometryCode.from_tree` accepts `local_dim`, `branching`, `depth`
and `seed`. To compare product and entangled inputs on two copies of your
code tensor, pass the tensor and the retained sites to
`verify_holographic_entropies`. Put the logical axis first.

For `FloquetHoneycombDynamicalQECEngine`, pass three ordered groups of
site pairs, one each for X, Y and Z. Every group must cover all sites
exactly once. Select `x_site` and `z_site` for the fault probes. The returned
logical probabilities group computational outcomes by pair parity.
`evaluate` updates a state vector. Materializing a full matrix with
`pauli_op` needs a separate, larger allocation.

For `QuantumSingularValueHolonomyEngine`, supply a nonzero real spectrum
with both signs in the interval [−1, 1], a polynomial coefficient vector in
ascending order and an evolution time. The spectrum determines the signal
dimension. The coefficient count determines the degree. Leave a margin
below unit modulus on the unit circle for numerical factorization. The
engine computes signal rotations once and reuses them. An optional
`effective_basis` with orthonormal columns specifies the subspace for
unitary evolution. `SovereignQuantumContinuum` requires four columns
for its braid.

The composite experiments take initialized components. The four-state
Majorana braid in `HyperCoupledQuantumContinuum` needs a four-column
isometry whenever the signal or logical space has more than four states.
Use `spectral_embedding` and `logical_embedding` for those maps. Spaces
with fewer than four states cannot carry that braid.

## Choose a backend

| Option | Execution |
| --- | --- |
| `auto` | Selects the OpenQML C99 CPU extension when installed, otherwise NumPy. |
| `cpu` | Requires the compiled C99 extension. |
| `numpy` | Uses the portable NumPy path. |
| `cuda` | Uses the current NVIDIA device. Requires a CUDA-enabled PyTorch build, Triton 3.4 or later, and compute capability 8.0 or newer. |

Install `openqml[gpu]` for the packaged CUDA dependencies on Linux
x86-64, then construct `QuantumOmegaClosedLoop(backend="cuda")`. The
individual study constructors accept the same option. Read `engine.backend`
to confirm the selected path.

The C99 and Triton kernels handle batched matrix products for Kraus channels,
Stiefel updates, Bures–Wasserstein calculations, and SU(4) encoding. They also
assemble state and derivative overlaps for active learning and the SLD-QFIM.
NumPy handles SVD and eigendecompositions on the CPU. On the CUDA path,
PyTorch handles those decompositions on the device. The numerical work uses
double precision. Data generation and the SU(8) training sweeps run on the CPU.
[Compute kernels](compute.md#dense-quantum-ai-kernels)

## Mathematical interfaces

Kraus operators $K_i$ evolve a density matrix as
$\rho' = \sum_i K_i\rho K_i^\dagger$. The reported trace-preservation error is
$\lVert\sum_i K_i^\dagger K_i - I\rVert_F$. The bosonic code also measures how
far the operators $V^\dagger K_i^\dagger K_j V$ deviate from scalar multiples of
the logical identity for the first three loss operators in the truncated model.
The code isometry $V$ is projected so that $V^\dagger V$ stays close to identity.
The recovery update uses a small proximal term anchored to the previous
isometry to stabilize directions with zero singular values.

For the continual-learning update, an eigenvalue $\lambda_i$ of the accumulated
Fisher matrix receives a weight $\gamma/(\lambda_i+\gamma)$. This reduces the
new-task step in directions that strongly change previous states. The replay
term adds gradients based on fidelity and readout probabilities of selected
examples from past tasks.

The Born readout evaluates $p_k = \operatorname{Tr}(E_k\rho')$ for measurement
operators $E_k$. The optical study adds simulated detector noise to the readout
scores before comparing the predicted labels with the generated labels. The
subword study uses nearest class prototypes and measures the change from
reversing token order on the full complex density matrices.

## Use individual components

| Task | API |
| --- | --- |
| Turn Unicode characters into statevectors or density matrices | `CharacterQuantumVocabulary`, `CharacterQuantumEncoder`, `QuantumEncodingConfig` |
| Get outcome probabilities for a state | `BornRulePOVMDecoder.born_probabilities`, `pretty_good_measurement_povm` |
| Align source and target state ensembles | `fit_unitary_domain_adapter`, `fit_kraus_domain_adapter` |
| Build a Fisher subspace or choose an informative state | `qfim_pure_state`, `build_qfim_subspace`, `select_epistemic_query` |
| Inspect noise, recovery, or state representations | `petz_recovery_map`, `PetzBayesianRetrodictionEngine`, `LPDOState` |
| Return a circuit for the layered rotation and CNOT-ring ansatz | `export_to_openqml_circuit(params, num_qubits)` |

### Connect encoders and channels to a circuit

```python
import numpy as np
import openqml as oq

vocab = oq.CharacterQuantumVocabulary().fit_texts(["quantum"])
encoder = oq.CharacterQuantumEncoder(vocab, oq.QuantumEncodingConfig(num_qubits=2))
token = vocab.encode_chars("q")[0]
prepared = encoder.to_circuit(token, position=0)
engine = oq.QuantumOmegaClosedLoop()
channel = engine.petz_kl.to_circuit(sigma=np.eye(4) / 4)
rho = oq.density_matrix(prepared.compose(channel))
print(rho.trace().real)
```

The encoder includes the position and current angles in the circuit. Call
`to_circuit` again after changing the parameters. Omit `sigma` for the
two-wire noise channel alone. Set `t` with `sigma` for a rotated Petz map.
`engine.qam_oov.to_circuit(n_classes)` returns the associative memory
channel. For four classes it has three wires. Use
`compose(block, qubits=(3, 0, 2))` to place that block on chosen wires
of a larger circuit. Both channels use Kraus operators and yield density
matrices.

### Train the rotation layers

The export helper takes a real array shaped `(layers, num_qubits, 3)` in
`RZ–RY–RZ` gate order and returns an `openqml.ir.Circuit`. With at least two wires,
each layer ends with a CNOT ring. The circuit can be simulated using
`openqml.statevector` or exported using `openqml.convert`. See the [conversion guide](interoperability.md#quantum-ai-circuit-export).

For trainable angles, use `oq.hardware_efficient_layer_spec(num_qubits, layers)`.
Pass the flattened angles to `oq.LayerCheckpoint(spec, angles.ravel())`. With
`input_layers=1`, the first layer instead takes the features
`angles[0].ravel()` and the remaining angles are weights. The default readout
returns one Z expectation per wire. The same specification works with the
[PyTorch, JAX and Flax interfaces](hybrid-training.md).

HQ-QID covers two- and three-qubit states along with the 11-level photon-loss
model and the 12-dimensional transfer task. A dense statevector stores $2^n$
amplitudes, and a dense density matrix stores $4^n$ entries for $n$ qubits.
For trainable PyTorch, JAX, and Flax layers and their gradient options, see
[hybrid training](hybrid-training.md).

## Technical reading

- Knill and Laflamme derive the error-correction condition used to define the bosonic code residual. [A Theory of Quantum Error-Correcting Codes](https://arxiv.org/abs/quant-ph/9604034)
- Junge et al. describe recovery maps derived from a channel and a reference state. [Universal Recovery Maps and Approximate Sufficiency of Quantum Relative Entropy](https://doi.org/10.1007/s00023-018-0716-0)
- Stokes et al. explain how to use quantum-state geometry in parameter updates. [Quantum Natural Gradient](https://quantum-journal.org/papers/q-2020-05-25-269/)
- Chen and Zhang examine plasticity in continual quantum learning. [Intrinsic Preservation of Plasticity in Continual Quantum Learning](https://arxiv.org/abs/2511.17228)
- Bhatia, Jain, and Lim develop the matrix distance and barycenter used in the transfer study. [On the Bures–Wasserstein Distance Between Positive Definite Matrices](https://doi.org/10.1016/j.exmath.2018.01.002)
- Ding et al. study which quantum states to label when the number of labels is limited. [Quantum Active Learning](https://arxiv.org/abs/2405.18230)
